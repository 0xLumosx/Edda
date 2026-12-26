import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  BookOpenText,
  CaretDown,
  CaretLeft,
  CaretRight,
  DownloadSimple,
  FileText,
  MagicWand,
  MagnifyingGlass,
  Sparkle,
  Trash,
  UploadSimple,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import { SAMPLE_DPO_JSONL, SAMPLE_NOVEL_JSONL } from '../data/presets';
import { api } from '../lib/api';
import type { DatasetContentResponse, DatasetItem } from '../types';

interface DatasetsViewProps {
  showToast: (msg: string) => void;
  onStartTrainingWithDataset: (datasetId: string) => void;
}

const FORMAT_LABELS: Record<string, string> = {
  alpaca: 'Alpaca SFT',
  sharegpt: 'ShareGPT SFT',
  messages: 'Messages SFT',
  text_cpt: '纯文本 CPT',
  dpo_preference: 'DPO 偏好对',
};

function formatDate(ts: number): string {
  const d = new Date(ts);
  return `${d.getMonth() + 1}/${d.getDate()} ${String(d.getHours()).padStart(2, '0')}:${String(
    d.getMinutes()
  ).padStart(2, '0')}`;
}

export const DatasetsView: React.FC<DatasetsViewProps> = ({
  showToast,
  onStartTrainingWithDataset,
}) => {
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const [name, setName] = useState('');
  const [filename, setFilename] = useState('novel_sft.jsonl');
  const [content, setContent] = useState('');
  const [splitMode, setSplitMode] = useState<'chapter' | 'length'>('chapter');
  const [chunkChars, setChunkChars] = useState(1800);
  const [overlapChars, setOverlapChars] = useState(150);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Full-text paginated viewer state
  const [viewerDs, setViewerDs] = useState<DatasetItem | null>(null);
  const [viewerPage, setViewerPage] = useState<DatasetContentResponse | null>(null);
  const [viewerLoading, setViewerLoading] = useState(false);
  const [viewerQuery, setViewerQuery] = useState('');
  const [viewerOffset, setViewerOffset] = useState(0);
  const VIEWER_LIMIT = 25;

  // Reverse-outline SFT synthesizer state
  const [synthDs, setSynthDs] = useState<DatasetItem | null>(null);
  const [synthOutputName, setSynthOutputName] = useState('');
  const [synthTheme, setSynthTheme] = useState('');
  const [synthStyleHint, setSynthStyleHint] = useState('白描冷峻，克制精准，靠动作与景物推进张力');
  const [synthMaxSamples, setSynthMaxSamples] = useState(30);
  const [synthProvider, setSynthProvider] = useState<'worker' | 'external'>('worker');
  const [extBaseUrl, setExtBaseUrl] = useState('https://api.deepseek.com/v1');
  const [extModel, setExtModel] = useState('deepseek-chat');
  const [extApiKey, setExtApiKey] = useState('');
  const [synthRunning, setSynthRunning] = useState(false);
  const [synthProgress, setSynthProgress] = useState<{ current: number; total: number } | null>(null);
  const [synthError, setSynthError] = useState<string | null>(null);

  const loadDatasets = async () => {
    try {
      const res = await api.datasets();
      setDatasets(res.datasets);
    } catch (err: any) {
      setError(err?.message || '读取数据集列表失败');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDatasets();
  }, []);

  const loadViewerPage = async (ds: DatasetItem, offset: number, q: string) => {
    setViewerLoading(true);
    try {
      const res = await api.datasetContent(ds.id, { offset, limit: VIEWER_LIMIT, q });
      setViewerPage(res);
      setViewerOffset(offset);
    } catch (err: any) {
      showToast(err?.message || '读取全文失败');
    } finally {
      setViewerLoading(false);
    }
  };

  const openFullViewer = (ds: DatasetItem) => {
    setViewerDs(ds);
    setViewerQuery('');
    setViewerOffset(0);
    setViewerPage(null);
    loadViewerPage(ds, 0, '');
  };

  const openSynthesizer = (ds: DatasetItem) => {
    setSynthDs(ds);
    setSynthOutputName(`${ds.name}-记忆对齐SFT`);
    setSynthError(null);
    setSynthProgress(null);
  };

  const handleRunSynthesize = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!synthDs || synthRunning) return;
    setSynthRunning(true);
    setSynthError(null);
    setSynthProgress({ current: 0, total: Math.min(synthMaxSamples, synthDs.sampleCount) });

    try {
      await api.synthesizeSftStream(
        synthDs.id,
        {
          outputName: synthOutputName.trim() || `${synthDs.name}-记忆对齐SFT`,
          bookTheme: synthTheme.trim(),
          styleHint: synthStyleHint.trim(),
          maxSamples: synthMaxSamples,
          provider: synthProvider,
          externalConfig:
            synthProvider === 'external'
              ? {
                  baseUrl: extBaseUrl.trim(),
                  apiKey: extApiKey.trim(),
                  model: extModel.trim(),
                }
              : undefined,
        },
        (evt) => {
          if (evt.type === 'progress') {
            setSynthProgress({ current: evt.current || 0, total: evt.total || synthMaxSamples });
          } else if (evt.type === 'done' && evt.dataset) {
            setDatasets((prev) => [evt.dataset!, ...prev]);
            showToast(`反向提炼完成：已生成「${evt.dataset.name}」（${evt.dataset.sampleCount} 条记忆对齐 SFT）`);
            setSynthDs(null);
          }
        }
      );
    } catch (err: any) {
      setSynthError(err?.message || '反向提炼失败');
    } finally {
      setSynthRunning(false);
    }
  };

  const isRawTextFile = /\.(txt|md)$/i.test(filename);

  const handleFileChange = async (file: File | null) => {
    if (!file) return;
    setError(null);
    try {
      const text = await file.text();
      setFilename(file.name);
      if (!name.trim()) {
        setName(file.name.replace(/\.[^.]+$/, ''));
      }
      setContent(text);
    } catch {
      setError('读取本地文件失败，请确认文件为 UTF-8 文本格式');
    }
  };

  const handleLoadBuiltInSample = (kind: 'sft' | 'dpo') => {
    if (kind === 'dpo') {
      setName('去AI味偏好对比示例');
      setFilename('sample_novel_dpo.jsonl');
      setContent(SAMPLE_DPO_JSONL);
      setError(null);
      showToast('已填入 DPO 偏好对示例（chosen / rejected），点击「入库并校验」即可用于 DPO 微调');
      return;
    }
    setName('白描悬疑示例语料');
    setFilename('sample_novel_sft.jsonl');
    setContent(SAMPLE_NOVEL_JSONL);
    setError(null);
    showToast('已填入 12 条中文小说 SFT 示例语料，点击「入库并校验」即可入库');
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!content.trim()) {
      setError('请先选择文件、粘贴语料，或点击载入示例数据集');
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const res = await api.uploadDataset({
        name: name.trim() || filename.replace(/\.[^.]+$/, '') || '未命名语料',
        filename,
        content,
        chunkOptions: isRawTextFile ? { splitMode, chunkChars, overlapChars } : undefined,
      });
      setDatasets((prev) => [res.dataset, ...prev]);
      setExpandedId(res.dataset.id);
      setName('');
      setContent('');
      showToast(`已入库「${res.dataset.name}」（${res.dataset.sampleCount} 条样本，全员可见）`);
    } catch (err: any) {
      setError(err?.message || '入库校验失败');
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (ds: DatasetItem) => {
    if (!window.confirm(`确定删除数据集「${ds.name}」吗？已训练完成的模型不受影响。`)) {
      return;
    }
    try {
      await api.deleteDataset(ds.id);
      setDatasets((prev) => prev.filter((item) => item.id !== ds.id));
      if (viewerDs?.id === ds.id) setViewerDs(null);
      showToast(`已删除「${ds.name}」`);
    } catch (err: any) {
      showToast(err?.message || '删除失败');
    }
  };

  return (
    <div className="page-scroll">
      <div className="page-container">
        <header className="page-header">
          <div>
            <h1 className="page-title">团队数据集仓库</h1>
            <p className="page-desc">
              所有协作者上传的语料默认全员共享、可全文检索下载并直接用于发起训练；删除权限仅限上传者本人。支持 SFT、DPO 偏好对与纯文本原稿自动切分。
            </p>
          </div>
          <div className="toolbar-group">
            <button type="button" className="btn" onClick={() => handleLoadBuiltInSample('sft')}>
              <Sparkle size={14} />
              载入 SFT 示例
            </button>
            <button type="button" className="btn" onClick={() => handleLoadBuiltInSample('dpo')}>
              <Sparkle size={14} />
              载入 DPO 示例
            </button>
          </div>
        </header>

        <div className="split-grid">
          {/* Left: Ingest form */}
          <section className="panel" aria-label="上传与校验数据集">
            <div className="panel-head">
              <h2 className="panel-title">导入新语料</h2>
              <span className="panel-meta">.jsonl · .json · .txt · .md</span>
            </div>

            {error && (
              <div className="error-card" role="alert">
                <div style={{ display: 'flex', gap: 8 }}>
                  <WarningCircle size={16} style={{ color: 'var(--status-error)', flexShrink: 0, marginTop: 2 }} />
                  <span>{error}</span>
                </div>
              </div>
            )}

            <form className="form-stack" onSubmit={handleUpload}>
              <input
                ref={fileInputRef}
                type="file"
                accept=".jsonl,.json,.txt,.md"
                className="sr-only"
                onChange={(e) => handleFileChange(e.target.files?.[0] || null)}
              />

              <button
                type="button"
                className="dropzone"
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  handleFileChange(e.dataTransfer.files?.[0] || null);
                }}
              >
                <UploadSimple size={20} style={{ color: 'var(--text-secondary)' }} />
                <span className="dropzone-title">
                  {content ? `已载入：${filename}` : '点击选择本地文件，或拖拽到此处'}
                </span>
                <span className="dropzone-sub">
                  支持 Alpaca / ShareGPT / Messages / DPO（prompt+chosen+rejected）或纯文本原稿（上限 25MB）
                </span>
              </button>

              <div className="form-row-2">
                <div className="field-group">
                  <label className="field-label" htmlFor="ds-name">
                    数据集名称
                  </label>
                  <input
                    id="ds-name"
                    className="minimal-input"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="例如：雾港白描文风 v1"
                  />
                </div>
                <div className="field-group">
                  <label className="field-label" htmlFor="ds-file">
                    格式后缀（决定解析方式）
                  </label>
                  <input
                    id="ds-file"
                    className="minimal-input mono"
                    value={filename}
                    onChange={(e) => setFilename(e.target.value)}
                    placeholder="novel.jsonl 或 novel.txt"
                  />
                </div>
              </div>

              {isRawTextFile && (
                <div className="subpanel">
                  <div className="field-label" style={{ marginBottom: 8 }}>
                    小说原文自动切分（入库后可一键反向提炼为记忆对齐 SFT）
                  </div>
                  <div className="segmented" style={{ marginBottom: 10 }}>
                    <button
                      type="button"
                      className={`segmented-item ${splitMode === 'chapter' ? 'is-active' : ''}`}
                      onClick={() => setSplitMode('chapter')}
                    >
                      优先按章节标题切分
                    </button>
                    <button
                      type="button"
                      className={`segmented-item ${splitMode === 'length' ? 'is-active' : ''}`}
                      onClick={() => setSplitMode('length')}
                    >
                      按字数定长滑窗
                    </button>
                  </div>
                  <div className="form-row-2">
                    <div className="field-group">
                      <label className="field-label" htmlFor="ds-chunk">
                        单段目标字数
                      </label>
                      <input
                        id="ds-chunk"
                        type="number"
                        min={300}
                        max={8000}
                        step={100}
                        className="minimal-input mono"
                        value={chunkChars}
                        onChange={(e) => setChunkChars(Number(e.target.value) || 1800)}
                      />
                    </div>
                    <div className="field-group">
                      <label className="field-label" htmlFor="ds-overlap">
                        段落重叠字数
                      </label>
                      <input
                        id="ds-overlap"
                        type="number"
                        min={0}
                        max={1000}
                        step={50}
                        className="minimal-input mono"
                        value={overlapChars}
                        onChange={(e) => setOverlapChars(Number(e.target.value) || 0)}
                      />
                    </div>
                  </div>
                </div>
              )}

              <div className="field-group">
                <label className="field-label" htmlFor="ds-content">
                  内容预览或直接粘贴
                </label>
                <textarea
                  id="ds-content"
                  className="minimal-textarea mono"
                  rows={7}
                  value={content}
                  onChange={(e) => setContent(e.target.value)}
                  placeholder='{"instruction":"写一段雾港雨夜对话","input":"","output":"..."}'
                />
              </div>

              <button type="submit" className="btn btn--primary" disabled={submitting}>
                {submitting ? '校验并入库中…' : '入库并校验格式'}
              </button>
            </form>
          </section>

          {/* Right: Shared Dataset list */}
          <section className="panel" aria-label="团队共享数据集列表">
            <div className="panel-head">
              <h2 className="panel-title">全员共享数据集</h2>
              <span className="panel-meta tabular">{datasets.length} 份</span>
            </div>

            {loading ? (
              <div className="empty-inline">正在读取…</div>
            ) : datasets.length === 0 ? (
              <div className="empty-inline">
                团队还没有上传任何语料。可以点击右上角「载入 SFT 示例」或「载入 DPO 示例」快速体验。
              </div>
            ) : (
              <div className="row-list">
                {datasets.map((ds) => {
                  const isOpen = expandedId === ds.id;
                  return (
                    <div key={ds.id} className="row-item">
                      <div className="row-item-main">
                        <button
                          type="button"
                          className="row-expand-btn"
                          onClick={() => setExpandedId(isOpen ? null : ds.id)}
                          aria-expanded={isOpen}
                        >
                          {isOpen ? <CaretDown size={14} /> : <CaretRight size={14} />}
                          <FileText size={15} style={{ color: 'var(--text-muted)', flexShrink: 0 }} />
                          <span className="row-item-title">{ds.name}</span>
                          <span className="model-tag">{FORMAT_LABELS[ds.format] || ds.format}</span>
                        </button>

                        <div className="row-item-actions">
                          <button
                            type="button"
                            className="btn btn--ghost"
                            onClick={() => openFullViewer(ds)}
                            title="分页查看全部样本"
                          >
                            <BookOpenText size={14} />
                            <span>全文</span>
                          </button>
                          <a
                            className="btn btn--ghost"
                            href={api.datasetDownloadUrl(ds.id)}
                            download
                            title="下载完整 JSONL 文件"
                          >
                            <DownloadSimple size={14} />
                          </a>
                          {ds.format === 'text_cpt' && (
                            <button
                              type="button"
                              className="btn btn--ghost"
                              onClick={() => openSynthesizer(ds)}
                              title="反向提炼为主旨+角色卡+细纲→正文 SFT"
                            >
                              <MagicWand size={14} />
                              <span>提炼 SFT</span>
                            </button>
                          )}
                          <button
                            type="button"
                            className="btn"
                            onClick={() => onStartTrainingWithDataset(ds.id)}
                          >
                            <span>去训练</span>
                            <ArrowRight size={13} />
                          </button>
                          {ds.isOwner && (
                            <button
                              type="button"
                              className="icon-btn"
                              onClick={() => handleDelete(ds)}
                              aria-label={`删除 ${ds.name}`}
                              title="仅上传者本人可删除"
                            >
                              <Trash size={14} />
                            </button>
                          )}
                        </div>
                      </div>

                      <div className="row-item-meta">
                        <span>上传者：{ds.ownerName || '协作者'}{ds.isOwner ? '（我）' : ''}</span>
                        <span>·</span>
                        <span className="tabular">{ds.sampleCount} 条样本</span>
                        <span>·</span>
                        <span className="tabular">共 {ds.totalChars.toLocaleString()} 字</span>
                        <span>·</span>
                        <span className="tabular">均长 {ds.avgChars} 字</span>
                        <span>·</span>
                        <span className="mono">{formatDate(ds.createdAt)}</span>
                      </div>

                      {isOpen && ds.preview && ds.preview.length > 0 && (
                        <div className="preview-box">
                          {ds.preview.map((rec, idx) => (
                            <pre key={idx} className="preview-record mono">
                              {JSON.stringify(rec, null, 2).slice(0, 620)}
                            </pre>
                          ))}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        </div>
      </div>

      {/* Slide-over Full-Text Dataset Reader Drawer */}
      {viewerDs && (
        <>
          <div className="inspector-backdrop" onClick={() => setViewerDs(null)} aria-hidden="true" />
          <aside className="inspector-drawer inspector-drawer--wide" aria-label="数据集全文阅览">
            <div className="drawer-header">
              <div style={{ minWidth: 0 }}>
                <h2 className="drawer-title">{viewerDs.name}</h2>
                <span className="panel-meta">
                  上传者：{viewerDs.ownerName} · {FORMAT_LABELS[viewerDs.format] || viewerDs.format} · 共{' '}
                  {viewerDs.sampleCount} 条
                </span>
              </div>
              <div className="toolbar-group">
                <a className="btn" href={api.datasetDownloadUrl(viewerDs.id)} download>
                  <DownloadSimple size={14} />
                  <span>下载 JSONL</span>
                </a>
                <button type="button" className="icon-btn" onClick={() => setViewerDs(null)} aria-label="关闭">
                  <X size={15} />
                </button>
              </div>
            </div>

            <form
              className="toolbar-group"
              onSubmit={(e) => {
                e.preventDefault();
                loadViewerPage(viewerDs, 0, viewerQuery);
              }}
            >
              <div className="input-with-icon" style={{ flex: 1 }}>
                <MagnifyingGlass size={14} className="input-icon" />
                <input
                  className="minimal-input minimal-input--icon"
                  value={viewerQuery}
                  onChange={(e) => setViewerQuery(e.target.value)}
                  placeholder="输入角色名或关键词检索全文…"
                />
              </div>
              <button type="submit" className="btn">
                检索
              </button>
            </form>

            {viewerLoading ? (
              <div className="empty-inline">正在读取样本…</div>
            ) : !viewerPage || viewerPage.items.length === 0 ? (
              <div className="empty-inline">未匹配到任何样本。</div>
            ) : (
              <>
                <div className="field-label-row">
                  <span className="panel-meta tabular">
                    显示第 {viewerPage.offset + 1}–{viewerPage.offset + viewerPage.items.length} 条（共匹配{' '}
                    {viewerPage.matched} / {viewerPage.total} 条）
                  </span>
                  <div className="toolbar-group">
                    <button
                      type="button"
                      className="btn btn--ghost"
                      disabled={viewerOffset <= 0}
                      onClick={() => loadViewerPage(viewerDs, Math.max(0, viewerOffset - VIEWER_LIMIT), viewerQuery)}
                    >
                      <CaretLeft size={13} />
                      上一页
                    </button>
                    <button
                      type="button"
                      className="btn btn--ghost"
                      disabled={!viewerPage.hasMore}
                      onClick={() => loadViewerPage(viewerDs, viewerOffset + VIEWER_LIMIT, viewerQuery)}
                    >
                      下一页
                      <CaretRight size={13} />
                    </button>
                  </div>
                </div>

                <div className="viewer-records">
                  {viewerPage.items.map((item) => (
                    <div key={item.index} className="viewer-record-card">
                      <div className="viewer-record-head mono">#{item.index + 1}</div>
                      <pre className="viewer-record-body mono">
                        {JSON.stringify(item.record, null, 2)}
                      </pre>
                    </div>
                  ))}
                </div>
              </>
            )}
          </aside>
        </>
      )}

      {/* Slide-over Reverse-Outline Memory-Aligned SFT Synthesizer Drawer */}
      {synthDs && (
        <>
          <div
            className="inspector-backdrop"
            onClick={() => !synthRunning && setSynthDs(null)}
            aria-hidden="true"
          />
          <aside className="inspector-drawer inspector-drawer--wide" aria-label="AI 反向提炼记忆对齐 SFT">
            <div className="drawer-header">
              <div>
                <h2 className="drawer-title">AI 反向提炼为记忆对齐 SFT</h2>
                <span className="panel-meta">
                  源语料：{synthDs.name}（{synthDs.sampleCount} 段纯文本）
                </span>
              </div>
              <button
                type="button"
                className="icon-btn"
                disabled={synthRunning}
                onClick={() => setSynthDs(null)}
                aria-label="关闭"
              >
                <X size={15} />
              </button>
            </div>

            <p className="field-hint">
              自动逐段反推出【全书主旨 + 角色状态卡 + 前序账本 + 本场细纲】，与原文正文配对生成与写作台完全同构的 Messages SFT 数据集。
            </p>

            {synthError && (
              <div className="error-card" role="alert">
                <div style={{ display: 'flex', gap: 8 }}>
                  <WarningCircle size={16} style={{ color: 'var(--status-error)', flexShrink: 0, marginTop: 2 }} />
                  <span>{synthError}</span>
                </div>
              </div>
            )}

            <form className="form-stack" onSubmit={handleRunSynthesize}>
              <div className="field-group">
                <label className="field-label" htmlFor="sy-name">
                  输出新数据集名称
                </label>
                <input
                  id="sy-name"
                  className="minimal-input"
                  value={synthOutputName}
                  onChange={(e) => setSynthOutputName(e.target.value)}
                  disabled={synthRunning}
                />
              </div>

              <div className="field-group">
                <label className="field-label" htmlFor="sy-theme">
                  作品主旨参考（可选，帮助每条样本保持统一母题）
                </label>
                <input
                  id="sy-theme"
                  className="minimal-input"
                  value={synthTheme}
                  onChange={(e) => setSynthTheme(e.target.value)}
                  placeholder="例如：北方旧港的代际沉默与真相追寻"
                  disabled={synthRunning}
                />
              </div>

              <div className="form-row-2">
                <div className="field-group">
                  <label className="field-label" htmlFor="sy-style">
                    文风基调参考
                  </label>
                  <input
                    id="sy-style"
                    className="minimal-input"
                    value={synthStyleHint}
                    onChange={(e) => setSynthStyleHint(e.target.value)}
                    disabled={synthRunning}
                  />
                </div>
                <div className="field-group">
                  <label className="field-label" htmlFor="sy-max">
                    本次最多提炼段数（1–200）
                  </label>
                  <input
                    id="sy-max"
                    type="number"
                    min={1}
                    max={200}
                    className="minimal-input mono"
                    value={synthMaxSamples}
                    onChange={(e) => setSynthMaxSamples(Math.max(1, Math.min(200, Number(e.target.value) || 30)))}
                    disabled={synthRunning}
                  />
                </div>
              </div>

              <div className="field-group">
                <label className="field-label">反向提炼所用模型通道</label>
                <div className="segmented">
                  <button
                    type="button"
                    className={`segmented-item ${synthProvider === 'worker' ? 'is-active' : ''}`}
                    onClick={() => setSynthProvider('worker')}
                    disabled={synthRunning}
                  >
                    在线 Edda 推理节点
                  </button>
                  <button
                    type="button"
                    className={`segmented-item ${synthProvider === 'external' ? 'is-active' : ''}`}
                    onClick={() => setSynthProvider('external')}
                    disabled={synthRunning}
                  >
                    临时外部 OpenAI 兼容 API（不抢写作卡）
                  </button>
                </div>
              </div>

              {synthProvider === 'external' && (
                <div className="subpanel form-stack">
                  <div className="form-row-2">
                    <div className="field-group">
                      <label className="field-label" htmlFor="sy-url">
                        API Base URL
                      </label>
                      <input
                        id="sy-url"
                        className="minimal-input mono"
                        value={extBaseUrl}
                        onChange={(e) => setExtBaseUrl(e.target.value)}
                        placeholder="https://api.deepseek.com/v1"
                        disabled={synthRunning}
                      />
                    </div>
                    <div className="field-group">
                      <label className="field-label" htmlFor="sy-mod">
                        模型名称
                      </label>
                      <input
                        id="sy-mod"
                        className="minimal-input mono"
                        value={extModel}
                        onChange={(e) => setExtModel(e.target.value)}
                        placeholder="deepseek-chat 或 qwen-plus"
                        disabled={synthRunning}
                      />
                    </div>
                  </div>
                  <div className="field-group">
                    <label className="field-label" htmlFor="sy-key">
                      API Key（仅本次请求内存使用，不落盘不存库）
                    </label>
                    <input
                      id="sy-key"
                      type="password"
                      className="minimal-input mono"
                      value={extApiKey}
                      onChange={(e) => setExtApiKey(e.target.value)}
                      placeholder="sk-..."
                      disabled={synthRunning}
                    />
                  </div>
                </div>
              )}

              {synthProgress && (
                <div className="progress-block">
                  <div className="progress-meta">
                    <span>正在反向提炼…</span>
                    <span className="mono">
                      {synthProgress.current} / {synthProgress.total}
                    </span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${Math.min(
                          100,
                          Math.round((synthProgress.current / Math.max(1, synthProgress.total)) * 100)
                        )}%`,
                      }}
                    />
                  </div>
                </div>
              )}

              <button type="submit" className="btn btn--primary" disabled={synthRunning}>
                <MagicWand size={14} />
                <span>{synthRunning ? '正在批量提炼…' : '开始反向提炼并入库'}</span>
              </button>
            </form>
          </aside>
        </>
      )}
    </div>
  );
};
