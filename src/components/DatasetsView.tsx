import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  CaretDown,
  CaretRight,
  FileText,
  Sparkle,
  Trash,
  UploadSimple,
  WarningCircle,
} from '@phosphor-icons/react';
import { SAMPLE_NOVEL_JSONL } from '../data/presets';
import { api } from '../lib/api';
import type { DatasetItem } from '../types';

interface DatasetsViewProps {
  showToast: (msg: string) => void;
  onStartTrainingWithDataset: (datasetId: string) => void;
}

const FORMAT_LABELS: Record<string, string> = {
  alpaca: 'Alpaca SFT',
  sharegpt: 'ShareGPT SFT',
  messages: 'Messages SFT',
  text_cpt: '纯文本 CPT',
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
  const [chunkChars, setChunkChars] = useState(1500);
  const [overlapChars, setOverlapChars] = useState(150);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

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

  const handleLoadBuiltInSample = () => {
    setName('白描悬疑示例语料');
    setFilename('sample_novel_sft.jsonl');
    setContent(SAMPLE_NOVEL_JSONL);
    setError(null);
    showToast('已填入 12 条中文小说 SFT 示例语料，点击「入库并校验」即可使用');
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
        chunkOptions: isRawTextFile
          ? { splitMode, chunkChars, overlapChars }
          : undefined,
      });
      setDatasets((prev) => [res.dataset, ...prev]);
      setExpandedId(res.dataset.id);
      setName('');
      setContent('');
      showToast(`已入库「${res.dataset.name}」（${res.dataset.sampleCount} 条样本）`);
    } catch (err: any) {
      setError(err?.message || '入库校验失败');
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (ds: DatasetItem) => {
    if (!window.confirm(`确定删除数据集「${ds.name}」吗？已训练完成的 LoRA 权重不受影响。`)) {
      return;
    }
    try {
      await api.deleteDataset(ds.id);
      setDatasets((prev) => prev.filter((item) => item.id !== ds.id));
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
            <h1 className="page-title">数据集仓库</h1>
            <p className="page-desc">
              仅当前账号可见。支持上传 Alpaca / ShareGPT / Messages 格式的 JSONL / JSON，或直接导入长篇 TXT / MD 原文自动切分。
            </p>
          </div>
          <button type="button" className="btn" onClick={handleLoadBuiltInSample}>
            <Sparkle size={14} />
            载入示例小说训练集
          </button>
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
                  支持 JSONL / JSON 结构化指令对，或纯文本小说原稿（单次上限 25MB）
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
                    placeholder="例如：冷峻悬疑文风 v1"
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
                    小说原文自动切分（CPT 语料）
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
                        onChange={(e) => setChunkChars(Number(e.target.value) || 1500)}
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

              <p className="field-hint">
                后续将在此接入「AI 反向提炼细纲」流水线，把长篇小说原文自动合成（大纲 → 正文）SFT 样本对。
              </p>
            </form>
          </section>

          {/* Right: Dataset list */}
          <section className="panel" aria-label="已有数据集列表">
            <div className="panel-head">
              <h2 className="panel-title">我的私有数据集</h2>
              <span className="panel-meta tabular">{datasets.length} 份</span>
            </div>

            {loading ? (
              <div className="empty-inline">正在读取…</div>
            ) : datasets.length === 0 ? (
              <div className="empty-inline">
                还没有上传任何语料。可以点击右上角「载入示例小说训练集」快速体验完整 LoRA 训练闭环。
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
                          <FileText size={15} style={{ color: 'var(--text-muted)' }} />
                          <span className="row-item-title">{ds.name}</span>
                          <span className="model-tag">
                            {FORMAT_LABELS[ds.format] || ds.format}
                          </span>
                        </button>

                        <div className="row-item-actions">
                          <button
                            type="button"
                            className="btn"
                            onClick={() => onStartTrainingWithDataset(ds.id)}
                          >
                            <span>发起训练</span>
                            <ArrowRight size={13} />
                          </button>
                          <button
                            type="button"
                            className="icon-btn"
                            onClick={() => handleDelete(ds)}
                            aria-label={`删除 ${ds.name}`}
                            title="删除数据集"
                          >
                            <Trash size={14} />
                          </button>
                        </div>
                      </div>

                      <div className="row-item-meta">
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
    </div>
  );
};
