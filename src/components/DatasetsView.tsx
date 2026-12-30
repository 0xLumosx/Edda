import { BookPanel } from './BookPanel';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  ArrowsClockwise,
  BookOpenText,
  CaretDown,
  CaretLeft,
  CaretRight,
  CheckCircle,
  DownloadSimple,
  FileText,
  MagicWand,
  MagnifyingGlass,
  Sparkle,
  Stop,
  Tag,
  Trash,
  UploadSimple,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import { SAMPLE_DPO_JSONL, SAMPLE_NOVEL_JSONL } from '../data/presets';
import { ProofDrawer } from './ProofDrawer';
import { api } from '../lib/api';
import type {
  DatasetCleaningStats,
  DatasetContentResponse,
  DatasetItem,
  EditorBrainConfig,
  SynthCheckpointInfo,
  AuthUser,
} from '../types';

interface DatasetsViewProps {
  isActive?: boolean;
  currentUser: AuthUser;
  datasetsVersion: number;
  onSynthActivityChange?: (info: {
    active: boolean;
    current: number;
    total: number;
    fileName: string;
  }) => void;
  showToast: (msg: string) => void;
  onStartTrainingWithDataset: (datasetId: string) => void;
}

type BatchSynthItemStatus = {
  state: 'pending' | 'running' | 'done' | 'error';
  current?: number;
  total?: number;
  error?: string;
  outputName?: string;
};

function datasetClass(ds: DatasetItem) {
  if (ds.format==='text_cpt') return 'CPT';
  if (ds.format==='dpo_preference') return 'DPO';
  return ['messages','alpaca','sharegpt'].includes(ds.format)?'SFT':'其他';
}

function originalAttachment(f:QueuedUploadFile) {
  const bytes=f.rawBytes || new TextEncoder().encode(f.text);
  let binary='';
  for(let i=0;i<bytes.length;i+=24576) binary+=String.fromCharCode(...bytes.subarray(i,i+24576));
  return {name:f.fileName,base64:btoa(binary)};
}

function mergeDatasetsById(incoming: DatasetItem[], existing: DatasetItem[]): DatasetItem[] {
  const map = new Map<string, DatasetItem>();
  for (const item of incoming) map.set(item.id, item);
  for (const item of existing) {
    if (!map.has(item.id)) map.set(item.id, item);
  }
  return [...map.values()].sort((a, b) => b.createdAt - a.createdAt);
}

type EncodingStatus = 'utf8' | 'converted' | 'non-utf8';

interface QueuedUploadFile {
  id: string;
  fileName: string;
  sizeBytes: number;
  ext: string;
  encodingStatus: EncodingStatus;
  encodingLabel: string;
  fallbackCharset: 'gb18030' | 'utf-16le' | 'utf-16be';
  text: string;
  previewSnippet: string;
  rawBytes?: Uint8Array;
}

const FORMAT_LABELS: Record<string, string> = {
  alpaca: 'Alpaca SFT',
  sharegpt: 'ShareGPT SFT',
  messages: 'Messages SFT',
  text_cpt: '纯文本 CPT',
  dpo_preference: 'DPO 偏好对',
};

const SUPPORTED_EXT_RE = /\.(jsonl|json|txt|md)$/i;

function formatDate(ts: number): string {
  const d = new Date(ts);
  return `${d.getMonth() + 1}/${d.getDate()} ${String(d.getHours()).padStart(2, '0')}:${String(
    d.getMinutes()
  ).padStart(2, '0')}`;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function parseTagsInput(raw: string): string[] {
  const parts = raw.split(/[,，、;；\n]+/);
  const seen = new Set<string>();
  const out: string[] = [];
  for (const p of parts) {
    const clean = p.trim().replace(/^#+/, '').slice(0, 32);
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(clean);
    if (out.length >= 12) break;
  }
  return out;
}

function decodeWithFallbackCharset(bytes: Uint8Array, charset: 'gb18030' | 'utf-16le' | 'utf-16be'): string {
  try {
    return new TextDecoder(charset).decode(bytes).replace(/^\uFEFF/, '');
  } catch {
    if (charset === 'gb18030') {
      try {
        return new TextDecoder('gbk').decode(bytes).replace(/^\uFEFF/, '');
      } catch {
        return new TextDecoder('utf-8').decode(bytes).replace(/^\uFEFF/, '');
      }
    }
    return new TextDecoder('utf-8').decode(bytes).replace(/^\uFEFF/, '');
  }
}

async function inspectFileEncoding(file: File): Promise<QueuedUploadFile> {
  const buf = await file.arrayBuffer();
  const bytes = new Uint8Array(buf);
  const extMatch = file.name.match(/(\.[^.]+)$/);
  const ext = extMatch ? extMatch[1].toLowerCase() : '.txt';
  const id = `${file.name}_${file.size}_${file.lastModified}_${Math.random().toString(36).slice(2, 6)}`;

  // 1. Check UTF-16 BOMs first
  if (bytes.length >= 2 && bytes[0] === 0xff && bytes[1] === 0xfe) {
    const sample = decodeWithFallbackCharset(bytes.subarray(0, 4096), 'utf-16le');
    return {
      id,
      fileName: file.name,
      sizeBytes: file.size,
      ext,
      encodingStatus: 'non-utf8',
      encodingLabel: '非 UTF-8（UTF-16LE）',
      fallbackCharset: 'utf-16le',
      text: '',
      previewSnippet: sample.slice(0, 140),
      rawBytes: bytes,
    };
  }
  if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) {
    const sample = decodeWithFallbackCharset(bytes.subarray(0, 4096), 'utf-16be');
    return {
      id,
      fileName: file.name,
      sizeBytes: file.size,
      ext,
      encodingStatus: 'non-utf8',
      encodingLabel: '非 UTF-8（UTF-16BE）',
      fallbackCharset: 'utf-16be',
      text: '',
      previewSnippet: sample.slice(0, 140),
      rawBytes: bytes,
    };
  }

  // 2. Check UTF-8 BOM
  const hasUtf8Bom = bytes.length >= 3 && bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf;

  // 3. Detect NUL bytes in first 4KB (often BOM-less UTF-16 or binary)
  const probeLen = Math.min(bytes.length, 4096);
  let evenNuls = 0;
  let oddNuls = 0;
  for (let i = 0; i < probeLen; i++) {
    if (bytes[i] === 0) {
      if (i % 2 === 0) evenNuls += 1;
      else oddNuls += 1;
    }
  }
  if (evenNuls + oddNuls >= 4) {
    const charset: 'utf-16le' | 'utf-16be' = oddNuls >= evenNuls ? 'utf-16le' : 'utf-16be';
    const sample = decodeWithFallbackCharset(bytes.subarray(0, 4096), charset);
    return {
      id,
      fileName: file.name,
      sizeBytes: file.size,
      ext,
      encodingStatus: 'non-utf8',
      encodingLabel: `非 UTF-8（疑似 ${charset.toUpperCase()}）`,
      fallbackCharset: charset,
      text: '',
      previewSnippet: sample.slice(0, 140),
      rawBytes: bytes,
    };
  }

  // 4. Strict fatal UTF-8 validation across full byte buffer
  try {
    const decoded = new TextDecoder('utf-8', { fatal: true }).decode(bytes).replace(/^\uFEFF/, '');
    return {
      id,
      fileName: file.name,
      sizeBytes: file.size,
      ext,
      encodingStatus: 'utf8',
      rawBytes: hasUtf8Bom ? bytes : undefined,
      encodingLabel: hasUtf8Bom ? 'UTF-8 (BOM)' : 'UTF-8',
      fallbackCharset: 'gb18030',
      text: decoded,
      previewSnippet: decoded.slice(0, 140),
    };
  } catch {
    const sample = decodeWithFallbackCharset(bytes.subarray(0, 4096), 'gb18030');
    return {
      id,
      fileName: file.name,
      sizeBytes: file.size,
      ext,
      encodingStatus: 'non-utf8',
      encodingLabel: '非 UTF-8（疑似 GBK/GB18030）',
      fallbackCharset: 'gb18030',
      text: '',
      previewSnippet: sample.slice(0, 140),
      rawBytes: bytes,
    };
  }
}

function summarizeCleaningStats(list: DatasetCleaningStats[]): string | null {
  const active = list.filter((s) => s && s.enabled);
  if (active.length === 0) return null;
  const removedChars = active.reduce((acc, s) => acc + (s.removedChars || 0), 0);
  const frontMatterChars = active.reduce((acc, s) => acc + (s.removedFrontMatterChars || 0), 0);
  const noiseChapters = active.reduce((acc, s) => acc + (s.removedNoiseChapters || 0), 0);
  const authorNotes = active.reduce((acc, s) => acc + (s.removedAuthorNoteLines || 0), 0);
  const watermarks = active.reduce(
    (acc, s) => acc + (s.removedWatermarkLines || 0) + (s.removedInlineWatermarks || 0),
    0
  );

  if (removedChars === 0 && noiseChapters === 0 && authorNotes === 0 && watermarks === 0) {
    return '自动清洗已执行：原稿本身较干净，未检测到感言、水印或乱码防盗章。';
  }

  const parts: string[] = [];
  if (frontMatterChars > 0) parts.push(`书首简介/版权/目录 ${frontMatterChars.toLocaleString()} 字`);
  if (noiseChapters > 0) parts.push(`感言/请假/防盗乱码章 ${noiseChapters} 章`);
  if (authorNotes > 0) parts.push(`作者求票/附言 ${authorNotes} 行`);
  if (watermarks > 0) parts.push(`盗版广告/网址水印 ${watermarks} 处`);

  return `自动清洗共去除 ${removedChars.toLocaleString()} 冗余字符${parts.length > 0 ? `（${parts.join(' · ')}）` : ''}。`;
}

export const DatasetsView: React.FC<DatasetsViewProps> = ({
  isActive = true,
  currentUser,
  datasetsVersion,
  onSynthActivityChange,
  showToast,
  onStartTrainingWithDataset,
}) => {
  const isAdmin = currentUser.role === 'admin';
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [datasetKind,setDatasetKind]=useState('全部');
  const [datasetQuery,setDatasetQuery]=useState('');
  const [makePair,setMakePair]=useState(true);
  const [openedBook,setOpenedBook]=useState<{id:string}>();
  const [proofDs,setProofDs]=useState<DatasetItem|null>(null);
  const [activeTagFilter, setActiveTagFilter] = useState<string>('ALL');

  const [name, setName] = useState('');
  const [filename, setFilename] = useState('novel_sft.jsonl');
  const [content, setContent] = useState('');
  const [tagsInput, setTagsInput] = useState('');
  const [queuedFiles, setQueuedFiles] = useState<QueuedUploadFile[]>([]);
  const [batchMode, setBatchMode] = useState<'separate' | 'merged'>('separate');
  const [autoClean, setAutoClean] = useState(true);
  const [splitMode, setSplitMode] = useState<'chapter' | 'length'>('chapter');
  const [chunkChars, setChunkChars] = useState(1000);
  const [overlapChars, setOverlapChars] = useState(0);
  const [submitting, setSubmitting] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<{ current: number; total: number; fileName: string } | null>(
    null
  );
  const [lastCleanNotice, setLastCleanNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const uploadAbortRef = useRef<AbortController | null>(null);
  const uploadStopRef = useRef(false);

  // Full-text paginated viewer state
  const [viewerDs, setViewerDs] = useState<DatasetItem | null>(null);
  const [viewerPage, setViewerPage] = useState<DatasetContentResponse | null>(null);
  const [viewerLoading, setViewerLoading] = useState(false);
  const [viewerQuery, setViewerQuery] = useState('');
  const [viewerOffset, setViewerOffset] = useState(0);
  const VIEWER_LIMIT = 25;

  // Batch selection & batch actions on uploaded datasets
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [grouping, setGrouping] = useState(false);
  const [groupSummary, setGroupSummary] = useState('');
  const [batchDeleting, setBatchDeleting] = useState(false);
  const [batchTagOpen, setBatchTagOpen] = useState(false);
  const [batchTagInput, setBatchTagInput] = useState('');
  const [batchTagMode, setBatchTagMode] = useState<'append' | 'replace'>('append');
  const [batchTagSaving, setBatchTagSaving] = useState(false);
  const selectAllRef = useRef<HTMLInputElement | null>(null);

  // Reverse-outline SFT synthesizer state (supports single & batch + per-chunk checkpoint resume + abort)
  const [checkpoints, setCheckpoints] = useState<Record<string, SynthCheckpointInfo>>({});
  const [editorBrain, setEditorBrain] = useState<EditorBrainConfig | null>(null);
  const [synthTargets, setSynthTargets] = useState<DatasetItem[]>([]);
  const migrating = synthTargets[0]?.format==='messages';
  const [repairPlots,setRepairPlots] = useState(false);
  const [scanningId,setScanningId] = useState('');
  const migration = migrating ? synthTargets[0]?.plotSummary : null;
  const [synthDrawerOpen, setSynthDrawerOpen] = useState(false);
  const [synthOutputName, setSynthOutputName] = useState('');
  const [synthNameSuffix, setSynthNameSuffix] = useState('-SFT');
  const [synthExtraTagsInput, setSynthExtraTagsInput] = useState('');
  const [synthTheme, setSynthTheme] = useState('');
  const [synthStyleHint, setSynthStyleHint] = useState('');
  const [synthMode, setSynthMode] = useState<'style_rewrite' | 'outline_prose'>('style_rewrite');
  const [synthCutoff, setSynthCutoff] = useState('1800');
  const [synthModel, setSynthModel] = useState('Qwen/Qwen3-14B');
  const [synthReport, setSynthReport] = useState<string[]>([]);
  const [synthMinQuality, setSynthMinQuality] = useState(3);
  const [synthMixReplay, setSynthMixReplay] = useState(true);
  const [synthMaxSamples, setSynthMaxSamples] = useState(120);
  const [synthResume, setSynthResume] = useState(true);
  const [synthProvider, setSynthProvider] = useState<'editor_api' | 'worker' | 'external'>('editor_api');
  const [extBaseUrl, setExtBaseUrl] = useState('https://api.deepseek.com/v1');
  const [extModel, setExtModel] = useState('deepseek-chat');
  const [extApiKey, setExtApiKey] = useState('');
  const [synthRunning, setSynthRunning] = useState(false);
  const [synthProgress, setSynthProgress] = useState<{
    fileIndex: number;
    fileTotal: number;
    fileName: string;
    current: number;
    total: number;
    keptCount?: number;
    reused?:number; extracted?:number;
    skippedLowQuality?: number;
    skippedFailed?: number;
    resumedFrom?: number;
  } | null>(null);
  const [synthItemStatuses, setSynthItemStatuses] = useState<Record<string, BatchSynthItemStatus>>({});
  const [synthError, setSynthError] = useState<string | null>(null);
  const synthStopRef = useRef(false);
  const synthAbortRef = useRef<AbortController | null>(null);
  const activeSynthIdRef = useRef<string | null>(null);
  const listRequest = useRef(0);
  const wasActive = useRef(isActive);

  const loadDatasets = async (silent = false) => {
    const request = ++listRequest.current;
    try {
      const [res, ckptRes] = await Promise.all([
        api.datasets(),
        api.synthCheckpoints().catch(() => ({ checkpoints: {} })),
      ]);
      if (request !== listRequest.current) return;
      setDatasets(res.datasets);
      setCheckpoints(ckptRes.checkpoints || {});
      const validIds = new Set(res.datasets.map((d) => d.id));
      setSelectedIds((prev) => prev.filter((id) => validIds.has(id)));
    } catch (err: any) {
      if (!silent && request === listRequest.current) setError(err?.message || '读取数据集列表失败');
    } finally {
      if (request === listRequest.current) setLoading(false);
    }
  };

  useEffect(() => {
    loadDatasets(datasetsVersion > 0);
  }, [datasetsVersion]);

  // The pane stays mounted. Offline imports and missed events leave its list stale.
  useEffect(() => {
    if (isActive && !wasActive.current) void loadDatasets(true);
    wasActive.current = isActive;
    if (!isActive) return;
    const onReturn = () => {
      if (document.visibilityState === 'visible') void loadDatasets(true);
    };
    document.addEventListener('visibilitychange', onReturn);
    return () => document.removeEventListener('visibilitychange', onReturn);
  }, [isActive]);

  useEffect(() => {
    if (!onSynthActivityChange) return;
    if (synthRunning) {
      onSynthActivityChange({
        active: true,
        current: synthProgress?.current || 0,
        total: synthProgress?.total || 0,
        fileName: synthProgress?.fileName || synthTargets[0]?.name || '',
      });
      return;
    }
    const serverRunning = Object.values(checkpoints).find((c) => c.running);
    if (serverRunning) {
      onSynthActivityChange({
        active: true,
        current: serverRunning.completedCount || 0,
        total: serverRunning.totalTarget || 0,
        fileName: serverRunning.datasetName || '',
      });
      return;
    }
    onSynthActivityChange({ active: false, current: 0, total: 0, fileName: '' });
  }, [synthRunning, synthProgress, synthTargets, checkpoints, onSynthActivityChange]);

  useEffect(() => {
    if (!isActive) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (synthDrawerOpen) {
          setSynthDrawerOpen(false);
          if (!synthRunning) setSynthTargets([]);
        } else if (viewerDs) {
          setViewerDs(null);
        }
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [isActive, synthDrawerOpen, synthRunning, viewerDs]);

  const hasServerRunningSynth = useMemo(
    () => !synthRunning && Object.values(checkpoints).some((c) => c.running),
    [synthRunning, checkpoints]
  );

  useEffect(() => {
    if (!hasServerRunningSynth) return;
    const timer = window.setInterval(() => {
      loadDatasets(true);
    }, 4000);
    return () => window.clearInterval(timer);
  }, [hasServerRunningSynth]);

  useEffect(() => {
    api
      .editorStatus()
      .then((res) => {
        setEditorBrain(res.editorBrain);
        setSynthProvider(res.editorBrain.ready ? 'editor_api' : 'worker');
      })
      .catch(() => {});
  }, []);

  const parsedTags = useMemo(() => parseTagsInput(tagsInput), [tagsInput]);

  const allTeamTags = useMemo(() => {
    const counts = new Map<string, number>();
    for (const ds of datasets) {
      for (const t of ds.tags || []) {
        counts.set(t, (counts.get(t) || 0) + 1);
      }
    }
    return [...counts.entries()].sort((a, b) => b[1] - a[1]);
  }, [datasets]);

  const searchResults=useMemo(()=>{
    const words=datasetQuery.normalize('NFKC').trim().toLowerCase().split(/\s+/);
    return datasets.filter(ds=>{
      if (activeTagFilter!=='ALL' && !ds.tags?.includes(activeTagFilter)) return false;
      const haystack=[ds.name,ds.filename,ds.id,ds.ownerName,ds.format,datasetClass(ds),...(ds.tags||[])]
        .join(' ').normalize('NFKC').toLowerCase();
      return words.every(w=>haystack.includes(w));
    });
  },[datasets,datasetQuery,activeTagFilter]);
  const filteredDatasets=datasetKind==='全部'?searchResults:searchResults.filter(ds=>datasetClass(ds)===datasetKind);
  const hiddenSelections=selectedIds.filter(id=>!filteredDatasets.some(ds=>ds.id===id)).length;
  function clearFilters() {setActiveTagFilter('ALL');setDatasetKind('全部');setDatasetQuery('');}

  useEffect(() => {
    if (activeTagFilter !== 'ALL' && !allTeamTags.some(([tag]) => tag === activeTagFilter)) {
      setActiveTagFilter('ALL');
    }
  }, [allTeamTags, activeTagFilter]);

  const hasQueuedFiles = queuedFiles.length > 0;
  const nonUtf8Files = useMemo(
    () => queuedFiles.filter((f) => f.encodingStatus === 'non-utf8'),
    [queuedFiles]
  );

  const txtOnly = hasQueuedFiles && queuedFiles.every(f=>f.ext==='.txt');
  const paired = txtOnly && makePair;
  const allQueuedRawText =
    hasQueuedFiles && queuedFiles.every((f) => f.ext === '.txt' || f.ext === '.md');
  const allQueuedJsonl = hasQueuedFiles && queuedFiles.every((f) => f.ext === '.jsonl');
  const canMergeQueued = queuedFiles.length > 1 && (allQueuedRawText || allQueuedJsonl);

  const hasRawTextInUpload = hasQueuedFiles
    ? queuedFiles.some((f) => f.ext === '.txt' || f.ext === '.md')
    : /\.(txt|md)$/i.test(filename);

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

  const selectedIdSet = useMemo(() => new Set(selectedIds), [selectedIds]);
  const selectedDatasets = useMemo(
    () => datasets.filter((d) => selectedIdSet.has(d.id)),
    [datasets, selectedIdSet]
  );
  const selectedDeletableDatasets = useMemo(
    () => selectedDatasets.filter((d) => d.isOwner || isAdmin),
    [selectedDatasets, isAdmin]
  );
  const selectedTextCptDatasets = useMemo(
    () => selectedDatasets.filter((d) => d.format === 'text_cpt' && !d.preview?.[0]?.edda),
    [selectedDatasets]
  );
  const allFilteredSelected =
    filteredDatasets.length > 0 && filteredDatasets.every((d) => selectedIdSet.has(d.id));
  const someFilteredSelected =
    filteredDatasets.some((d) => selectedIdSet.has(d.id)) && !allFilteredSelected;

  useEffect(() => {
    if (selectAllRef.current) {
      selectAllRef.current.indeterminate = someFilteredSelected;
    }
  }, [someFilteredSelected]);

  const toggleSelectOne = (id: string) => {
    setSelectedIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const toggleSelectAllFiltered = () => {
    const filteredIds = filteredDatasets.map((d) => d.id);
    if (allFilteredSelected) {
      const drop = new Set(filteredIds);
      setSelectedIds((prev) => prev.filter((id) => !drop.has(id)));
    } else {
      setSelectedIds((prev) => [...new Set([...prev, ...filteredIds])]);
    }
  };

  const closeSynthDrawer = () => {
    setSynthDrawerOpen(false);
    if (!synthRunning) {
      setSynthTargets([]);
    }
  };

  const openSynthesizer = (targets: DatasetItem | DatasetItem[]) => {
    if (synthRunning) {
      setSynthDrawerOpen(true);
      showToast('当前已有 SFT 提炼任务在后台运行，已为你展开进度窗口');
      return;
    }
    const list = Array.isArray(targets) ? targets : [targets];
    const eligible = list.filter(d=>!d.preview?.[0]?.edda && (d.format==='text_cpt'||(d.format==='messages' && d.plotSummary)));
    setRepairPlots(false);
    if (eligible.length === 0) {
      showToast('仅纯文本（text_cpt）数据集支持 AI 反向提炼 SFT');
      return;
    }
    setSynthTargets(eligible);
    setSynthDrawerOpen(true);
    if (eligible.length === 1) {
      const ck = checkpoints[eligible[0].id];
      const defSuffix = eligible[0].format==='messages' ? '-重建' : synthMode === 'style_rewrite' ? '-StyleRewrite-SFT' : '-Outline-SFT';
      setSynthOutputName(ck?.outputName || `${eligible[0].name}${defSuffix}`);
      if (ck?.maxSamples) {
        setSynthMaxSamples(Math.max(1, Math.min(2000, ck.maxSamples)));
      }
    }
    setSynthResume(true);
    setSynthNameSuffix('-SFT');
    if (editorBrain?.ready) {
      setSynthProvider('editor_api');
    }
    setSynthError(null);
    setSynthProgress(null);
    const initStatuses: Record<string, BatchSynthItemStatus> = {};
    for (const item of eligible) {
      const ck = checkpoints[item.id];
      initStatuses[item.id] = ck
        ? { state: 'pending', current: ck.completedCount, total: ck.totalTarget }
        : { state: 'pending' };
    }
    setSynthItemStatuses(initStatuses);
    synthStopRef.current = false;
  };

  const openMigration = async (ds:DatasetItem) => {
    if (synthRunning) { setSynthDrawerOpen(true); return; }
    setScanningId(ds.id);
    try {
      const {summary}=await api.scanPlots(ds.id);
      setDatasets(old=>old.map(d=>d.id===ds.id?{...d,plotSummary:summary}:d));
      openSynthesizer({...ds,plotSummary:summary});
    } catch (err:any) { showToast(err.message || '剧情检查失败'); }
    finally { setScanningId(''); }
  };

  const handleStopRemoteSynthesize = async (datasetId: string, datasetName: string) => {
    try {
      await api.stopSynthesizeSft(datasetId);
      showToast(`已停止「${datasetName}」的后台提炼，已完成进度已落盘保存`);
      await loadDatasets(true);
    } catch (err: any) {
      showToast(err?.message || '停止失败');
    }
  };

  const handleStopSynthesize = () => {
    synthStopRef.current = true;
    const activeId = activeSynthIdRef.current;
    if (activeId) {
      api.stopSynthesizeSft(activeId).catch(() => {});
    }
    synthAbortRef.current?.abort();
    showToast('已发送停止指令，已完成片段已安全落盘，随时可断点续传');
  };

  const handleClearTargetCheckpoints = async () => {
    const withCkpt = synthTargets.filter((t) => checkpoints[t.id]);
    if (withCkpt.length === 0) return;
    if (!window.confirm(`确定清空 ${withCkpt.length} 份语料的本地提炼断点并从头开始吗？`)) return;
    for (const item of withCkpt) {
      await api.clearSynthCheckpoint(item.id).catch(() => {});
    }
    await loadDatasets(true);
    setSynthItemStatuses((prev) => {
      const next = { ...prev };
      for (const item of withCkpt) next[item.id] = { state: 'pending' };
      return next;
    });
    showToast('已清空断点');
  };

  const handleRunSynthesize = async (e: React.FormEvent) => {
    e.preventDefault();
    if (synthTargets.length === 0 || synthRunning) return;
    const limit = Number(synthCutoff);
    if (!synthModel.trim() || !Number.isInteger(limit) || limit<256 || limit>16384) {
      setSynthError('请填写目标模型和 256 到 16384 之间的整数上限');
      return;
    }
    setSynthReport([]);
    setSynthRunning(true);
    setSynthError(null);
    synthStopRef.current = false;

    const extraTags = parseTagsInput(synthExtraTagsInput);
    const suffix = synthNameSuffix.trim() || '-SFT';
    const created: DatasetItem[] = [];
    const failed: string[] = [];
    let pausedAny = false;

    for (let idx = 0; idx < synthTargets.length; idx++) {
      if (synthStopRef.current) break;
      const ds = synthTargets[idx];
      const outName =
        synthTargets.length === 1
          ? synthOutputName.trim() || `${ds.name}-SFT`
          : `${ds.name}${suffix}`;
      const targetCount = Math.min(synthMaxSamples, ds.sampleCount);
      const ctrl = new AbortController();
      synthAbortRef.current = ctrl;
      activeSynthIdRef.current = ds.id;

      setSynthProgress({
        fileIndex: idx + 1,
        fileTotal: synthTargets.length,
        fileName: ds.name,
        current: synthResume && checkpoints[ds.id] ? checkpoints[ds.id].completedCount : 0,
        total: targetCount,
      });
      setSynthItemStatuses((prev) => ({
        ...prev,
        [ds.id]: { state: 'running', current: 0, total: targetCount, outputName: outName },
      }));

      try {
        await api.synthesizeSftStream(
          ds.id,
          {
            outputName: outName,
            bookTheme: migrating ? '' : synthTheme.trim(),
            styleHint: migrating ? '' : synthStyleHint.trim(),
            synthMode, migrate:migrating, repair:migrating && repairPlots,
            targetModel:synthModel.trim(), cutoffLen:limit,
            minQualityScore: migrating ? 1 : synthMinQuality,
            mixGeneralReplay: synthMixReplay,
            replayRatio: synthMixReplay ? 0.2 : 0,
            maxSamples: synthMaxSamples,
            extraTags,
            resume: synthResume,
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
              const cur = evt.current || 0;
              const tot = evt.total || targetCount;
              setSynthProgress({
                fileIndex: idx + 1,
                fileTotal: synthTargets.length,
                fileName: ds.name,
                current: cur,
                total: tot,
                keptCount: evt.keptCount, reused:evt.reused, extracted:evt.extracted,
                skippedLowQuality: evt.skippedLowQuality,
                skippedFailed: evt.skippedFailed,
                resumedFrom: evt.resumedFrom,
              });
              setSynthItemStatuses((prev) => ({
                ...prev,
                [ds.id]: { state: 'running', current: cur, total: tot, outputName: outName },
              }));
            } else if (evt.type === 'paused') {
              pausedAny = true;
              setSynthItemStatuses((prev) => ({
                ...prev,
                [ds.id]: {
                  state: 'pending',
                  current: evt.completedCount || 0,
                  total: evt.totalTarget || targetCount,
                  outputName: outName,
                },
              }));
            } else if (evt.type === 'done' && evt.dataset) {
              created.push(evt.dataset);
              const stats = evt.synthStats;
              if (stats?.maxTokens) {
                const details = stats.failures?.slice(0,4).map(e=>'第 '+(e.index+1)+' 段 '+e.reason).join('。');
                const info = [ds.name+'　复用 '+stats.reused+' 条，新提炼 '+stats.extracted+' 条，编辑请求 '+stats.apiCalls+' 次，待补提 '+stats.needsRepair+' 条，未匹配 '+stats.unmatched+' 条，异常 '+stats.invalid+' 条。最长 '+stats.maxTokens+' / '+limit+' tokens，重拆 '+stats.splitCount+' 次，超限跳过 '+stats.overBudget+' 段，回放跳过 '+stats.skippedReplay+' 条，质检未通过 '+stats.skippedFailed+' 条（含超限）',details].filter(Boolean).join('。');
                setSynthReport(old=>[...old,info]);
              }
              setDatasets((prev) => mergeDatasetsById([evt.dataset!], prev));
              setCheckpoints((prev) => {
                const next = { ...prev };
                delete next[ds.id];
                return next;
              });
              setSynthItemStatuses((prev) => ({
                ...prev,
                [ds.id]: {
                  state: 'done',
                  current: evt.dataset!.sampleCount,
                  total: evt.dataset!.sampleCount,
                  outputName: evt.dataset!.name,
                },
              }));
            }
          },
          ctrl.signal
        );
      } catch (err: any) {
        if (err?.name === 'AbortError' || synthStopRef.current) {
          pausedAny = true;
          setSynthItemStatuses((prev) => ({
            ...prev,
            [ds.id]: {
              ...prev[ds.id],
              state: 'pending',
              outputName: outName,
            },
          }));
          break;
        }
        const msg = err?.message || '反向提炼失败（已完成片段已自动落盘保存）';
        failed.push(`${ds.name}：${msg}`);
        setSynthItemStatuses((prev) => ({
          ...prev,
          [ds.id]: { state: 'error', error: msg, outputName: outName },
        }));
      } finally {
        synthAbortRef.current = null;
        activeSynthIdRef.current = null;
      }
    }

    setSynthRunning(false);
    await loadDatasets(true);

    if (created.length > 0) {
      if (synthTargets.length === 1) {
        showToast(`反向提炼完成：已生成「${created[0].name}」（${created[0].sampleCount} 条 SFT）`);
      } else {
        const totalSamples = created.reduce((acc, d) => acc + d.sampleCount, 0);
        showToast(
          `批量提炼完成：成功 ${created.length} / ${synthTargets.length} 份（共 ${totalSamples} 条 SFT）`
        );
      }
    } else if (pausedAny) {
      showToast('已暂停提炼，已完成进度已落盘保存，下次点击「继续提炼」即可断点续传');
    }

    if (failed.length > 0) {
      const errMsg = failed.join('；');
      setSynthError(errMsg);
      showToast(`SFT 提炼异常：${errMsg}`);
    } else if (!pausedAny && !synthStopRef.current) {
      setSynthDrawerOpen(false);
      setSynthTargets([]);
      setSelectedIds([]);
    }
  };

  const prepareWorks = async () => {
    if (grouping || !window.confirm('每份原文将作为一部独立作品或互不重叠的作品集。请确认没有把同一本书拆成多份。系统将新建数据集，测试作品不会参与训练。')) return;
    setGrouping(true);
    setGroupSummary('');
    try {
      const r = await api.buildWorkCorpus(selectedIds);
      const list = (split: string) => r.works.filter(w => w.split === split).map(w => w.name).join('、');
      setGroupSummary([
        '已生成 ' + r.stages.join('、'),
        '训练 ' + list('train'), '验证 ' + list('validation'), '留出测试 ' + list('test'),
        '未纳入的已有消息 ' + r.skipped + ' 条。只有两侧都有足够样本才创建长上下文和偏好集。',
      ].join('。'));
      setSelectedIds([]);
      await loadDatasets(true);
    } catch (err: any) {
      setGroupSummary(err.message || '分组失败');
    } finally {
      setGrouping(false);
    }
  };

  const handleBatchDelete = async () => {
    if (selectedDeletableDatasets.length === 0 || batchDeleting) return;
    const skippedCount = selectedDatasets.length - selectedDeletableDatasets.length;
    const includesOthers = selectedDeletableDatasets.some((d) => !d.isOwner);
    const msg =
      skippedCount > 0
        ? `确定批量删除你上传的 ${selectedDeletableDatasets.length} 份数据集吗？（其余 ${skippedCount} 份为其他协作者上传，将自动跳过；已训练完成的模型不受影响）`
        : includesOthers
          ? `确定批量删除选中的 ${selectedDeletableDatasets.length} 份数据集吗？（包含其他协作者上传的数据集；已训练完成的模型不受影响）`
          : `确定批量删除选中的 ${selectedDeletableDatasets.length} 份数据集吗？已训练完成的模型不受影响。`;
    if (!window.confirm(msg)) return;

    setBatchDeleting(true);
    try {
      const res = await api.batchDeleteDatasets(selectedDeletableDatasets.map((d) => d.id));
      const delSet = new Set(res.deletedIds || []);
      setDatasets((prev) => prev.filter((d) => !delSet.has(d.id)));
      setSelectedIds((prev) => prev.filter((id) => !delSet.has(id)));
      if (viewerDs && delSet.has(viewerDs.id)) setViewerDs(null);
      showToast(
        res.skippedIds?.length
          ? `已批量删除 ${delSet.size} 份数据集（跳过 ${res.skippedIds.length} 份无权限数据集）`
          : `已批量删除 ${delSet.size} 份数据集`
      );
    } catch (err: any) {
      showToast(err?.message || '批量删除失败');
    } finally {
      setBatchDeleting(false);
    }
  };

  const handleBatchTagSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (selectedIds.length === 0 || batchTagSaving) return;
    const tags = parseTagsInput(batchTagInput);
    if (batchTagMode === 'append' && tags.length === 0) {
      showToast('请先输入至少一个标签');
      return;
    }
    setBatchTagSaving(true);
    try {
      const res = await api.batchTagDatasets({
        ids: selectedIds,
        tags,
        mode: batchTagMode,
      });
      await loadDatasets(true);
      setBatchTagInput('');
      setBatchTagOpen(false);
      showToast(
        res.skippedIds?.length
          ? `已更新 ${res.updatedIds.length} 份数据集标签（跳过 ${res.skippedIds.length} 份无权限条目）`
          : `已为 ${res.updatedIds.length} 份数据集更新标签`
      );
    } catch (err: any) {
      showToast(err?.message || '批量更新标签失败');
    } finally {
      setBatchTagSaving(false);
    }
  };

  const handleFilesSelected = async (fileList: FileList | File[] | null) => {
    if (!fileList || fileList.length === 0) return;
    setError(null);
    setLastCleanNotice(null);

    const incoming = Array.from(fileList);
    const valid = incoming.filter((f) => SUPPORTED_EXT_RE.test(f.name));
    const skippedCount = incoming.length - valid.length;
    if (valid.length === 0) {
      setError('仅支持 .txt / .md / .jsonl / .json 格式的文本语料文件。');
      return;
    }

    try {
      const inspected = await Promise.all(valid.map((f) => inspectFileEncoding(f)));
      setQueuedFiles((prev) => {
        const existingKeys = new Set(prev.map((p) => `${p.fileName}::${p.sizeBytes}`));
        const merged = [...prev];
        for (const item of inspected) {
          const k = `${item.fileName}::${item.sizeBytes}`;
          if (!existingKeys.has(k)) {
            merged.push(item);
            existingKeys.add(k);
          }
        }
        merged.sort((a, b) => a.fileName.localeCompare(b.fileName, 'zh-CN', { numeric: true }));
        return merged;
      });
      setContent('');
      if (valid.length === 1 && !name.trim() && queuedFiles.length === 0) {
        setName(valid[0].name.replace(/\.[^.]+$/, ''));
      }
      if (fileInputRef.current) fileInputRef.current.value = '';

      const nonUtf8Cnt = inspected.filter((i) => i.encodingStatus === 'non-utf8').length;
      if (nonUtf8Cnt > 0) {
        showToast(`检测到 ${nonUtf8Cnt} 个非 UTF-8 文件，请先点击「一键转 UTF-8」后再入库`);
      } else if (skippedCount > 0) {
        showToast(`已载入 ${inspected.length} 个 UTF-8 文件（已跳过 ${skippedCount} 个不支持的文件）`);
      }
    } catch {
      setError('读取本地文件失败，请确认文件可读。');
    }
  };

  const handleConvertFileToUtf8 = (fileId: string) => {
    setQueuedFiles((prev) =>
      prev.map((f) => {
        if (f.id !== fileId || f.encodingStatus !== 'non-utf8' || !f.rawBytes) return f;
        const decoded = decodeWithFallbackCharset(f.rawBytes, f.fallbackCharset);
        return {
          ...f,
          encodingStatus: 'converted',
          encodingLabel: `已转 UTF-8（原 ${f.fallbackCharset.toUpperCase()}）`,
          text: decoded,
          previewSnippet: decoded.slice(0, 140),
        };
      })
    );
    setError(null);
  };

  const handleConvertAllToUtf8 = () => {
    let count = 0;
    setQueuedFiles((prev) =>
      prev.map((f) => {
        if (f.encodingStatus !== 'non-utf8' || !f.rawBytes) return f;
        count += 1;
        const decoded = decodeWithFallbackCharset(f.rawBytes, f.fallbackCharset);
        return {
          ...f,
          encodingStatus: 'converted',
          encodingLabel: `已转 UTF-8（原 ${f.fallbackCharset.toUpperCase()}）`,
          text: decoded,
          previewSnippet: decoded.slice(0, 140),
        };
      })
    );
    if (count > 0) {
      setError(null);
      showToast(`已将 ${count} 个文件转为标准 UTF-8`);
    }
  };

  const handleRemoveQueuedFile = (fileId: string) => {
    setQueuedFiles((prev) => prev.filter((f) => f.id !== fileId));
  };

  const handleAppendQuickTag = (tag: string) => {
    const current = parseTagsInput(tagsInput);
    if (current.some((t) => t.toLowerCase() === tag.toLowerCase())) return;
    setTagsInput([...current, tag].join(', '));
  };

  const handleLoadBuiltInSample = (kind: 'sft' | 'dpo') => {
    setQueuedFiles([]);
    setLastCleanNotice(null);
    if (kind === 'dpo') {
      setName('去AI味偏好对比示例');
      setFilename('sample_novel_dpo.jsonl');
      setContent(SAMPLE_DPO_JSONL);
      setTagsInput('示例, DPO');
      setError(null);
      showToast('已填入 DPO 偏好对示例（chosen / rejected），点击「入库并校验」即可用于 DPO 微调');
      return;
    }
    setName('白描悬疑示例语料');
    setFilename('sample_novel_sft.jsonl');
    setContent(SAMPLE_NOVEL_JSONL);
    setTagsInput('示例, 白描悬疑');
    setError(null);
    showToast('已填入 12 条中文小说 SFT 示例语料，点击「入库并校验」即可入库');
  };

  const handleStopUpload = () => {
    uploadStopRef.current = true;
    uploadAbortRef.current?.abort();
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setLastCleanNotice(null);

    if (!hasQueuedFiles && !content.trim()) {
      setError('请先选择本地文件（支持多选），或直接粘贴语料 / 载入示例数据集。');
      return;
    }

    if (nonUtf8Files.length > 0) {
      setError(
        `有 ${nonUtf8Files.length} 个文件未通过 UTF-8 编码检测（${nonUtf8Files
          .slice(0, 3)
          .map((f) => f.fileName)
          .join('、')}${nonUtf8Files.length > 3 ? ' 等' : ''}）。请先点击「全部一键转 UTF-8」或移除后再上传。`
      );
      return;
    }

    setSubmitting(true);
    uploadStopRef.current = false;
    const createdList: DatasetItem[] = [];
    const cleanStatsList: DatasetCleaningStats[] = [];
    const failedMessages: string[] = [];
    let abortedByUser = false;

    try {
      if (paired) {
        for (const [index,f] of queuedFiles.entries()) {
          if (uploadStopRef.current) break;
          setUploadProgress({current:index+1,total:queuedFiles.length,fileName:f.fileName});
          const ctrl=new AbortController();
          uploadAbortRef.current=ctrl;
          const title=f.fileName.replace(/\.txt$/i,'');
          const job=await api.startBook({
            filename:f.fileName,name:queuedFiles.length===1 ? name.trim()||title : [name.trim(),title].filter(Boolean).join(' · '),
            tags:parsedTags,base64:originalAttachment(f).base64,
            encoding:f.encodingStatus==='utf8'?'utf-8':f.fallbackCharset,
          },ctrl.signal);
          setQueuedFiles(prev=>prev.filter(x=>x.id!==f.id));
          setOpenedBook({id:job.id});
        }
        if (!uploadStopRef.current) {setContent('');setName('');}
        return;
      }
      const commonChunk = { splitMode, chunkChars, overlapChars };
      const commonClean = { enabled: autoClean };

      if (!hasQueuedFiles) {
        const ctrl = new AbortController();
        uploadAbortRef.current = ctrl;
        const res = await api.uploadDataset(
          {
            name: name.trim() || filename.replace(/\.[^.]+$/, '') || '未命名语料',
            filename,
            content,
            tags: parsedTags,
            chunkOptions: /\.(txt|md)$/i.test(filename) ? commonChunk : undefined,
            cleanOptions: /\.(txt|md)$/i.test(filename) ? commonClean : undefined,
          },
          ctrl.signal
        );
        createdList.push(res.dataset);
        if (res.cleaningStats) cleanStatsList.push(res.cleaningStats);
      } else if (queuedFiles.length === 1) {
        const f = queuedFiles[0];
        const isRaw = f.ext === '.txt' || f.ext === '.md';
        setUploadProgress({ current: 1, total: 1, fileName: f.fileName });
        const ctrl = new AbortController();
        uploadAbortRef.current = ctrl;
        const res = await api.uploadDataset(
          {
            name: name.trim() || f.fileName.replace(/\.[^.]+$/, '') || '未命名语料',
            filename: f.fileName,
            content: f.text,
            originals: isRaw && f.rawBytes ? [originalAttachment(f)] : undefined,
            tags: parsedTags,
            chunkOptions: isRaw ? commonChunk : undefined,
            cleanOptions: isRaw ? commonClean : undefined,
          },
          ctrl.signal
        );
        createdList.push(res.dataset);
        if (res.cleaningStats) cleanStatsList.push(res.cleaningStats);
      } else if (batchMode === 'merged' && canMergeQueued) {
        setUploadProgress({
          current: 1,
          total: 1,
          fileName: `合并 ${queuedFiles.length} 个文件`,
        });
        const mergedExt = allQueuedJsonl ? '.jsonl' : '.txt';
        const mergedContent = allQueuedJsonl
          ? queuedFiles.map((f) => f.text.trim()).filter(Boolean).join('\n')
          : queuedFiles.map((f) => f.text.trim()).filter(Boolean).join('\n\n');
        const defaultMergedName =
          name.trim() ||
          `${queuedFiles[0].fileName.replace(/\.[^.]+$/, '')} 等 ${queuedFiles.length} 份合集`;
        const ctrl = new AbortController();
        uploadAbortRef.current = ctrl;
        const res = await api.uploadDataset(
          {
            name: defaultMergedName,
            filename: `merged_batch${mergedExt}`,
            content: mergedContent,
            originals: allQueuedRawText ? queuedFiles.map(originalAttachment) : undefined,
            tags: parsedTags,
            chunkOptions: allQueuedRawText ? commonChunk : undefined,
            cleanOptions: allQueuedRawText ? commonClean : undefined,
          },
          ctrl.signal
        );
        createdList.push(res.dataset);
        if (res.cleaningStats) cleanStatsList.push(res.cleaningStats);
      } else {
        // Upload each file individually with the exact same tags
        const prefix = name.trim();
        for (let i = 0; i < queuedFiles.length; i++) {
          if (uploadStopRef.current) {
            abortedByUser = true;
            break;
          }
          const f = queuedFiles[i];
          const isRaw = f.ext === '.txt' || f.ext === '.md';
          const stem = f.fileName.replace(/\.[^.]+$/, '');
          const dsName = prefix ? `${prefix} · ${stem}` : stem;
          setUploadProgress({ current: i + 1, total: queuedFiles.length, fileName: f.fileName });
          const ctrl = new AbortController();
          uploadAbortRef.current = ctrl;
          try {
            const res = await api.uploadDataset(
              {
                name: dsName,
                filename: f.fileName,
                content: f.text,
                originals: isRaw && f.rawBytes ? [originalAttachment(f)] : undefined,
                tags: parsedTags,
                chunkOptions: isRaw ? commonChunk : undefined,
                cleanOptions: isRaw ? commonClean : undefined,
              },
              ctrl.signal
            );
            createdList.push(res.dataset);
            if (res.cleaningStats) cleanStatsList.push(res.cleaningStats);
          } catch (itemErr: any) {
            if (itemErr?.name === 'AbortError' || uploadStopRef.current) {
              abortedByUser = true;
              break;
            }
            failedMessages.push(`${f.fileName}：${itemErr?.message || '入库失败'}`);
          }
        }
      }

      if (createdList.length > 0) {
        const newestFirst = [...createdList].reverse();
        setDatasets((prev) => mergeDatasetsById(newestFirst, prev));
        setExpandedId(newestFirst[0].id);
        const notice = summarizeCleaningStats(cleanStatsList);
        if (notice) setLastCleanNotice(notice);

        const totalSamples = createdList.reduce((acc, d) => acc + d.sampleCount, 0);
        const tagSuffix = parsedTags.length > 0 ? ` · 标签：${parsedTags.join(' / ')}` : '';
        if (abortedByUser) {
          const remaining = Math.max(0, queuedFiles.length - createdList.length);
          showToast(`已停止上传：已入库 ${createdList.length} 份，剩余 ${remaining} 份保留在队列中`);
        } else {
          showToast(
            createdList.length === 1
              ? `已入库「${createdList[0].name}」（${totalSamples} 条样本${tagSuffix}）`
              : `批量入库完成：成功 ${createdList.length} 份（共 ${totalSamples} 条样本${tagSuffix}）`
          );
        }

        if (failedMessages.length === 0 && !abortedByUser) {
          setQueuedFiles([]);
          setContent('');
          setName('');
        } else {
          const succeededNames = new Set(createdList.map((d) => d.filename));
          setQueuedFiles((prev) => prev.filter((f) => !succeededNames.has(f.fileName)));
        }
      } else if (abortedByUser) {
        showToast('已停止上传数据集');
      }

      if (failedMessages.length > 0) {
        setError(`部分文件入库失败（${failedMessages.length} 份）：${failedMessages.join('；')}`);
      }
    } catch (err: any) {
      if (err?.name === 'AbortError' || uploadStopRef.current) {
        showToast('已停止上传数据集');
      } else {
        setError(err?.message || '入库校验失败');
      }
    } finally {
      uploadAbortRef.current = null;
      uploadStopRef.current = false;
      setUploadProgress(null);
      setSubmitting(false);
    }
  };

  const handleDelete = async (ds: DatasetItem) => {
    const ownerPrefix = ds.isOwner ? '' : `${ds.ownerName || '其他协作者'}上传的`;
    if (!window.confirm(`确定删除${ownerPrefix}数据集「${ds.name}」吗？已训练完成的模型不受影响。`)) {
      return;
    }
    try {
      await api.deleteDataset(ds.id);
      setDatasets((prev) => prev.filter((item) => item.id !== ds.id));
      setSelectedIds((prev) => prev.filter((id) => id !== ds.id));
      if (viewerDs?.id === ds.id) setViewerDs(null);
      showToast(`已删除「${ds.name}」`);
    } catch (err: any) {
      showToast(err?.message || '删除失败');
    }
  };

  const totalQueuedBytes = useMemo(
    () => queuedFiles.reduce((acc, f) => acc + f.sizeBytes, 0),
    [queuedFiles]
  );

  return (
    <div className="page-scroll">
      <div className="page-container">
        <header className="page-header">
          <div>
            <h1 className="page-title">团队数据集仓库</h1>
            <p className="page-desc">
              支持批量多文件上传、UTF-8 编码自动检测与一键转码、统一标签归类，以及整本小说自动清洗（去简介/目录/版权、感言请假、作者求票、盗版广告水印与防盗乱码章）。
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

        <div className="split-grid ds-grid">
          {/* Left: Ingest form */}
          <section className="panel" aria-label="上传与校验数据集">
            <div className="panel-head">
              <h2 className="panel-title">批量导入与自动清洗</h2>
              <span className="panel-meta">.txt · .md · .jsonl · .json（支持多选）</span>
            </div>

            {error && (
              <div className="error-card" role="alert">
                <div style={{ display: 'flex', gap: 8 }}>
                  <WarningCircle size={16} style={{ color: 'var(--status-error)', flexShrink: 0, marginTop: 2 }} />
                  <span>{error}</span>
                </div>
              </div>
            )}

            {lastCleanNotice && (
              <div className="clean-summary-card" role="status">
                <div style={{ display: 'flex', gap: 8, alignItems: 'flex-start' }}>
                  <CheckCircle size={15} style={{ color: 'var(--status-ok)', flexShrink: 0, marginTop: 2 }} />
                  <span>{lastCleanNotice}</span>
                </div>
                <button
                  type="button"
                  className="icon-btn"
                  style={{ width: 24, height: 24 }}
                  onClick={() => setLastCleanNotice(null)}
                  aria-label="关闭清洗提示"
                >
                  <X size={12} />
                </button>
              </div>
            )}

            <form className="form-stack" onSubmit={handleUpload}>
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept=".jsonl,.json,.txt,.md"
                className="sr-only"
                onChange={(e) => handleFilesSelected(e.target.files)}
              />

              <button
                type="button"
                className="dropzone"
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  handleFilesSelected(e.dataTransfer.files);
                }}
              >
                <UploadSimple size={20} style={{ color: 'var(--text-secondary)' }} />
                <span className="dropzone-title">
                  {hasQueuedFiles
                    ? `已加入 ${queuedFiles.length} 个文件（共 ${formatBytes(totalQueuedBytes)}）· 点击可继续追加`
                    : '点击选择单个或多个本地文件，或批量拖拽到此处'}
                </span>
                <span className="dropzone-sub">
                  自动校验每个文件是否为 UTF-8 编码；非 UTF-8（如 GBK/GB18030）支持一键无损转码
                </span>
              </button>

              {hasQueuedFiles && (
                <div className="upload-queue">
                  <div className="upload-queue-head">
                    <span className="field-label">
                      待入库队列（{queuedFiles.length} 份 ·{' '}
                      {nonUtf8Files.length === 0
                        ? '全部通过 UTF-8 检测'
                        : `${nonUtf8Files.length} 份非 UTF-8 需先转码`}
                      ）
                    </span>
                    <div className="toolbar-group">
                      {nonUtf8Files.length > 0 && (
                        <button
                          type="button"
                          className="btn"
                          style={{ height: 26, padding: '0 9px', fontSize: 11.5 }}
                          onClick={handleConvertAllToUtf8}
                        >
                          <ArrowsClockwise size={12} />
                          <span>全部一键转 UTF-8</span>
                        </button>
                      )}
                      <button
                        type="button"
                        className="link-btn"
                        onClick={() => setQueuedFiles([])}
                        disabled={submitting}
                      >
                        清空列表
                      </button>
                    </div>
                  </div>

                  <div className="upload-queue-list">
                    {queuedFiles.map((qf) => (
                      <div key={qf.id} className="upload-file-row">
                        <div className="upload-file-main">
                          <span className="upload-file-name" title={qf.fileName}>
                            {qf.fileName}
                          </span>
                          <span className="upload-file-size mono">{formatBytes(qf.sizeBytes)}</span>
                        </div>
                        <div className="upload-file-right">
                          <span
                            className={`encoding-pill ${
                              qf.encodingStatus === 'non-utf8'
                                ? 'encoding-pill--err'
                                : 'encoding-pill--ok'
                            }`}
                          >
                            {qf.encodingLabel}
                          </span>
                          {qf.encodingStatus === 'non-utf8' && (
                            <button
                              type="button"
                              className="link-btn"
                              onClick={() => handleConvertFileToUtf8(qf.id)}
                            >
                              转 UTF-8
                            </button>
                          )}
                          <button
                            type="button"
                            className="icon-btn"
                            style={{ width: 24, height: 24 }}
                            onClick={() => handleRemoveQueuedFile(qf.id)}
                            disabled={submitting}
                            aria-label={`移除 ${qf.fileName}`}
                          >
                            <X size={12} />
                          </button>
                        </div>
                        {qf.encodingStatus === 'non-utf8' && qf.previewSnippet && (
                          <div className="upload-file-snippet">
                            转码预览：{qf.previewSnippet.replace(/\s+/g, ' ')}…
                          </div>
                        )}
                      </div>
                    ))}
                  </div>

                  {queuedFiles.length > 1 && !paired && (
                    <div style={{ marginTop: 8 }}>
                      <div className="field-label" style={{ marginBottom: 6 }}>
                        多文件入库方式（两种方式均统一打上相同标签）
                      </div>
                      <div className="segmented">
                        <button
                          type="button"
                          className={`segmented-item ${batchMode === 'separate' ? 'is-active' : ''}`}
                          onClick={() => setBatchMode('separate')}
                        >
                          逐个入库（保留各自文件名 · 同标签）
                        </button>
                        <button
                          type="button"
                          className={`segmented-item ${batchMode === 'merged' && canMergeQueued ? 'is-active' : ''}`}
                          disabled={!canMergeQueued}
                          onClick={() => setBatchMode('merged')}
                          title={canMergeQueued ? '按文件名自然排序合并为一份训练集' : '仅当队列全为 TXT/MD 或全为 JSONL 时可合并'}
                        >
                          合并为 1 份语料
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Shared tags for single or batch upload */}
              <div className="field-group">
                <label className="field-label" htmlFor="ds-tags">
                  统一标签（多个用逗号分隔，批量上传会给本批所有文件打上相同标签）
                </label>
                <input
                  id="ds-tags"
                  className="minimal-input"
                  value={tagsInput}
                  onChange={(e) => setTagsInput(e.target.value)}
                  placeholder="例如：白描悬疑, 精校原文, 第一卷"
                />
                {parsedTags.length > 0 && (
                  <div className="ds-tag-row" style={{ marginTop: 6 }}>
                    {parsedTags.map((t) => (
                      <span key={t} className="ds-tag">
                        <Tag size={10} />
                        <span>{t}</span>
                      </span>
                    ))}
                  </div>
                )}
                {allTeamTags.length > 0 && (
                  <div className="quick-chip-row" style={{ marginTop: 6 }}>
                    <span className="panel-meta" style={{ alignSelf: 'center' }}>
                      常用标签：
                    </span>
                    {allTeamTags.slice(0, 8).map(([t]) => (
                      <button
                        key={t}
                        type="button"
                        className="link-btn"
                        onClick={() => handleAppendQuickTag(t)}
                      >
                        + {t}
                      </button>
                    ))}
                  </div>
                )}
              </div>

              <div className="form-row-2">
                <div className="field-group">
                  <label className="field-label" htmlFor="ds-name">
                    {queuedFiles.length > 1 && (paired || batchMode === 'separate')
                      ? '批量命名前缀（可选，留空直接用原文件名）'
                      : '数据集名称'}
                  </label>
                  <input
                    id="ds-name"
                    className="minimal-input"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder={
                      queuedFiles.length > 1 && (paired || batchMode === 'separate')
                        ? '留空则用各自文件名，如：第一卷'
                        : '例如：雾港白描文风 v1'
                    }
                  />
                </div>
                {!hasQueuedFiles ? (
                  <div className="field-group">
                    <label className="field-label" htmlFor="ds-file">
                      格式后缀（手动粘贴时决定解析方式）
                    </label>
                    <input
                      id="ds-file"
                      className="minimal-input mono"
                      value={filename}
                      onChange={(e) => setFilename(e.target.value)}
                      placeholder="novel.jsonl 或 novel.txt"
                    />
                  </div>
                ) : (
                  <div className="field-group">
                    <label className="field-label">编码检测状态</label>
                    <div className="minimal-input" style={{ display: 'flex', alignItems: 'center', color: nonUtf8Files.length > 0 ? 'var(--status-error)' : 'var(--status-ok)' }}>
                      {nonUtf8Files.length > 0
                        ? `${nonUtf8Files.length} 个文件待转 UTF-8`
                        : `${queuedFiles.length} 个文件均为合法 UTF-8`}
                    </div>
                  </div>
                )}
              </div>

              {txtOnly && <div className="book-mode">
                <label><input type="checkbox" checked={makePair} onChange={e=>setMakePair(e.target.checked)}/>
                  整本校对并生成 CPT 和 SFT</label>
                {paired && <p className="field-hint">每份 TXT 单独保存原件、清洗并按章切分。先用本地 MacBERT 初筛，确认外发范围和提炼参数后才调用 DeepSeek。</p>}
              </div>}
              {hasRawTextInUpload && !paired && (
                <div className="subpanel">
                  <div className="field-label" style={{ marginBottom: 8 }}>
                    小说原文自动清洗与切分（入库后可一键反向提炼为 SFT）
                  </div>

                  <label className="check-pill" style={{ display: 'flex', marginBottom: 10, width: '100%' }}>
                    <input
                      type="checkbox"
                      checked={autoClean}
                      onChange={(e) => setAutoClean(e.target.checked)}
                    />
                    <span>
                      开启自动清洗：去除书首简介/版权页/目录、上架感言/请假条、作者求票话术、盗版广告水印与防盗乱码章
                    </span>
                  </label>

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
                        单段目标字数（方案A推荐 900–1100，自动去章标题与重复段）
                      </label>
                      <input
                        id="ds-chunk"
                        type="number"
                        min={300}
                        max={8000}
                        step={100}
                        className="minimal-input mono"
                        value={chunkChars}
                        onChange={(e) => setChunkChars(Number(e.target.value) || 1000)}
                      />
                    </div>
                    <div className="field-group">
                      <label className="field-label" htmlFor="ds-overlap">
                        段落重叠字数（SFT 推荐 0，纯 CPT 可设 100）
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

              {!hasQueuedFiles && (
                <div className="field-group">
                  <label className="field-label" htmlFor="ds-content">
                    或直接粘贴语料内容
                  </label>
                  <textarea
                    id="ds-content"
                    className="minimal-textarea mono"
                    rows={6}
                    value={content}
                    onChange={(e) => setContent(e.target.value)}
                    placeholder='{"instruction":"写一段雾港雨夜对话","input":"","output":"..."}'
                  />
                </div>
              )}

              <div className="toolbar-group">
                <button
                  type="submit"
                  className="btn btn--primary"
                  style={{ flex: 1 }}
                  disabled={submitting || nonUtf8Files.length > 0}
                >
                  {submitting
                    ? uploadProgress
                      ? `正在上传 (${uploadProgress.current}/${uploadProgress.total}) ${uploadProgress.fileName}…`
                      : '校验、清洗并入库中…'
                    : paired ? '上传并开始本地校对' : hasQueuedFiles && queuedFiles.length > 1
                      ? batchMode === 'merged' && canMergeQueued
                        ? `合并 ${queuedFiles.length} 个文件并入库`
                        : `批量入库 ${queuedFiles.length} 个文件（统一标签）`
                      : '校验并入库'}
                </button>
                {submitting && (
                  <button
                    type="button"
                    className="btn"
                    onClick={handleStopUpload}
                    style={{ color: 'var(--status-error)', borderColor: 'var(--status-error)' }}
                  >
                    <Stop size={13} weight="fill" />
                    <span>停止上传</span>
                  </button>
                )}
              </div>
            </form>
            <BookPanel key={currentUser.id} open={openedBook} refresh={()=>void loadDatasets(true)} />
          </section>

          {/* Right: Shared Dataset list */}
          <section className="panel" aria-label="团队共享数据集列表">
            <div className="panel-head">
              <h2 className="panel-title">全员共享数据集</h2>
              <span className="panel-meta tabular" style={{ display:'inline-flex', alignItems:'center', gap:6 }}>
                {filteredDatasets.length === datasets.length
                  ? `${datasets.length} 份`
                  : `${filteredDatasets.length} / ${datasets.length} 份`}
                <button type="button" className="icon-btn" aria-label="刷新数据集列表" title="刷新数据集列表"
                  onClick={() => void loadDatasets()} disabled={loading}>
                  <ArrowsClockwise size={16} />
                </button>
              </span>
            </div>

            <div className="ds-filter-tools">
              <div className="segmented" role="group" aria-label="数据类型">
                {['全部','CPT','SFT','DPO',...(datasets.some(d=>datasetClass(d)==='其他')?['其他']:[])].map(kind=>(
                  <button key={kind} className={'segmented-item'+(datasetKind===kind?' is-active':'')}
                    type="button" aria-pressed={kind===datasetKind} onClick={()=>setDatasetKind(kind)}>
                    {kind} <span className="tabular">{kind==='全部'?searchResults.length:searchResults.filter(d=>datasetClass(d)===kind).length}</span>
                  </button>
                ))}
              </div>
              <label className="ds-quick-search">
                <MagnifyingGlass size={16}/>
                <input type="search" value={datasetQuery} aria-label="搜索数据集" placeholder="搜索名称、文件、标签、上传者或 ID"
                  onChange={e=>setDatasetQuery(e.target.value)} />
              </label>
            </div>
            {synthRunning && !synthDrawerOpen && (
              <div className="ds-bg-synth-bar" role="status" aria-live="polite">
                <div className="ds-bg-synth-main">
                  <div className="ds-bg-synth-title-row">
                    <span className="status-dot status-dot--streaming" />
                    <span className="ds-bg-synth-title">
                      后台正在提炼 SFT：
                      {synthProgress?.fileTotal && synthProgress.fileTotal > 1
                        ? `第 ${synthProgress.fileIndex}/${synthProgress.fileTotal} 份 · ${synthProgress.fileName}`
                        : synthProgress?.fileName || synthTargets[0]?.name || '处理中'}
                    </span>
                    <span className="panel-meta mono tabular">
                      {synthProgress?.current || 0} / {synthProgress?.total || 0}
                      {synthProgress?.keptCount !== undefined
                        ? ` · 保留 ${synthProgress.keptCount}`
                        : ''}
                    </span>
                  </div>
                  <div className="progress-track" style={{ marginTop: 6 }}>
                    <div
                      className="progress-fill"
                      style={{
                        width: `${Math.min(
                          100,
                          Math.round(
                            ((synthProgress?.current || 0) / Math.max(1, synthProgress?.total || 1)) * 100
                          )
                        )}%`,
                      }}
                    />
                  </div>
                </div>
                <div className="ds-bg-synth-actions">
                  <button
                    type="button"
                    className="btn"
                    onClick={() => setSynthDrawerOpen(true)}
                  >
                    展开进度
                  </button>
                  <button
                    type="button"
                    className="btn btn--ghost ds-danger-btn"
                    onClick={handleStopSynthesize}
                  >
                    <Stop size={13} weight="fill" />
                    <span>停止</span>
                  </button>
                </div>
              </div>
            )}

            {allTeamTags.length > 0 && (
              <div className="tag-filter-bar" role="tablist" aria-label="按标签筛选数据集">
                <button
                  type="button"
                  className={`tag-filter-pill ${activeTagFilter === 'ALL' ? 'is-active' : ''}`}
                  onClick={() => setActiveTagFilter('ALL')}
                >
                  全部 ({datasets.length})
                </button>
                {allTeamTags.map(([tag, count]) => (
                  <button
                    key={tag}
                    type="button"
                    className={`tag-filter-pill ${activeTagFilter === tag ? 'is-active' : ''}`}
                    onClick={() => setActiveTagFilter(tag)}
                  >
                    <Tag size={10} />
                    <span>{tag}</span>
                    <span className="tabular">({count})</span>
                  </button>
                ))}
              </div>
            )}

            {filteredDatasets.length > 0 && !loading && (
              <div className="ds-batch-wrap">
                <div className="ds-batch-bar">
                  <label className="ds-select-all">
                    <input
                      ref={selectAllRef}
                      type="checkbox"
                      className="ds-row-check"
                      checked={allFilteredSelected}
                      onChange={toggleSelectAllFiltered}
                    />
                    <span>
                      {selectedIds.length > 0
                        ? `已选 ${selectedIds.length} 份${hiddenSelections?'（含筛选外 '+hiddenSelections+' 份）':''}`
                        : `全选当前列表 (${filteredDatasets.length})`}
                    </span>
                  </label>

                  {selectedIds.length > 0 && (
                    <div className="toolbar-group" style={{ flexWrap: 'wrap' }}>
                      <button type="button" className="btn" disabled={grouping || selectedTextCptDatasets.length < 2}
                        title="至少选三部独立原文，可同时选择对应的 Messages 改写数据"
                        onClick={prepareWorks}>
                        {grouping ? '正在分组…' : '按作品构建训练集'}
                      </button>
                      <button
                        type="button"
                        className="btn"
                        disabled={selectedTextCptDatasets.length === 0}
                        onClick={() => openSynthesizer(selectedTextCptDatasets)}
                        title={
                          selectedTextCptDatasets.length > 0
                            ? `批量对 ${selectedTextCptDatasets.length} 份纯文本语料反推 SFT`
                            : '所选语料中没有纯文本（text_cpt）条目'
                        }
                      >
                        <MagicWand size={13} />
                        <span>批量提炼 SFT ({selectedTextCptDatasets.length})</span>
                      </button>

                      <button
                        type="button"
                        className="btn btn--ghost"
                        onClick={() => setBatchTagOpen((v) => !v)}
                      >
                        <Tag size={13} />
                        <span>批量标签</span>
                      </button>

                      <button
                        type="button"
                        className="btn btn--ghost ds-danger-btn"
                        disabled={selectedDeletableDatasets.length === 0 || batchDeleting || hiddenSelections>0}
                        onClick={handleBatchDelete}
                        title={
                          selectedDeletableDatasets.length > 0
                            ? isAdmin
                              ? `批量删除选中的 ${selectedDeletableDatasets.length} 份数据集`
                              : `批量删除本人上传的 ${selectedDeletableDatasets.length} 份数据集`
                            : '所选数据集均非本人上传，仅上传者本人或管理员可删除'
                        }
                      >
                        <Trash size={13} />
                        <span>
                          {batchDeleting ? '删除中…' : `批量删除 (${selectedDeletableDatasets.length})`}
                        </span>
                      </button>

                      <button
                        type="button"
                        className="link-btn"
                        onClick={() => {
                          setSelectedIds([]);
                          setBatchTagOpen(false);
                        }}
                      >
                        取消选择
                      </button>
                    </div>
                  )}
                </div>

                {selectedIds.length > 0 && (
                  <p className="field-hint">按作品分组需至少三部互不重叠的作品，已确认边界的合集可和其他原文一起选，可同时选对应的 Messages 或偏好对，正例需能匹配原文。将分别生成 CPT、续写与收束、长上下文和偏好数据。</p>
                )}
                {synthReport.map((s,i)=><p key={i} className="field-hint" role="status">{s}</p>)}
                {groupSummary && <p className="field-hint" role="status">{groupSummary}</p>}
                {batchTagOpen && selectedIds.length > 0 && (
                  <form className="ds-batch-tag-form" onSubmit={handleBatchTagSubmit}>
                    <input
                      className="minimal-input"
                      style={{ flex: 1, minWidth: 160, height: 30 }}
                      value={batchTagInput}
                      onChange={(e) => setBatchTagInput(e.target.value)}
                      placeholder="输入标签，逗号分隔（如：白描长篇, 第一卷）"
                    />
                    <div className="segmented" style={{ width: 'auto' }}>
                      <button
                        type="button"
                        className={`segmented-item ${batchTagMode === 'append' ? 'is-active' : ''}`}
                        onClick={() => setBatchTagMode('append')}
                      >
                        追加
                      </button>
                      <button
                        type="button"
                        className={`segmented-item ${batchTagMode === 'replace' ? 'is-active' : ''}`}
                        onClick={() => setBatchTagMode('replace')}
                      >
                        覆盖
                      </button>
                    </div>
                    <button type="submit" className="btn btn--primary" style={{ height: 30 }} disabled={batchTagSaving}>
                      {batchTagSaving ? '保存中…' : '应用'}
                    </button>
                  </form>
                )}
              </div>
            )}

            {loading ? (
              <div className="empty-inline">正在读取…</div>
            ) : filteredDatasets.length === 0 ? (
              <div className="empty-inline">
                {datasets.length === 0
                  ? '团队还没有上传任何语料。可以批量拖入 .txt 小说原稿，或点击右上角载入示例。'
                  : <>没有匹配的数据集。 <button type="button" className="link-btn" onClick={clearFilters}>清空筛选</button></>}
              </div>
            ) : (
              <div className="row-list">
                {filteredDatasets.map((ds) => {
                  const isOpen = expandedId === ds.id;
                  const isSelected = selectedIdSet.has(ds.id);
                  return (
                    <div key={ds.id} className={`row-item ${isSelected ? 'is-selected' : ''}`}>
                      <div className="row-item-main">
                        <label
                          className="ds-row-check-wrap"
                          onClick={(e) => e.stopPropagation()}
                          title="选中以批量处理"
                        >
                          <input
                            type="checkbox"
                            className="ds-row-check"
                            checked={isSelected}
                            onChange={() => toggleSelectOne(ds.id)}
                            aria-label={`选择 ${ds.name}`}
                          />
                        </label>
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
                          {checkpoints[ds.id] && (
                            <span
                              className="model-tag model-tag--lora mono"
                              title={
                                checkpoints[ds.id].running
                                  ? '服务端正在后台提炼并逐段落盘'
                                  : '已逐段落盘保存进度，点击继续提炼即可断点续传'
                              }
                            >
                              {checkpoints[ds.id].running ? '后台提炼中 ' : '断点 '}
                              {checkpoints[ds.id].completedCount}/{checkpoints[ds.id].totalTarget}
                            </span>
                          )}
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
                          {ds.format === 'messages' && !ds.preview?.[0]?.edda && (
                            <button type="button" className="btn btn--ghost" disabled={!!scanningId}
                              onClick={()=>void openMigration(ds)} title="先核对原文和旧草稿，不调用编辑脑">
                              <ArrowsClockwise size={14} />
                              {scanningId===ds.id?'检查中…':'迁移与重建'}
                            </button>
                          )}
                          {ds.format === 'text_cpt' && !ds.preview?.[0]?.edda && (
                            checkpoints[ds.id]?.running && !synthRunning ? (
                              <button
                                type="button"
                                className="btn btn--ghost ds-danger-btn"
                                onClick={() => handleStopRemoteSynthesize(ds.id, ds.name)}
                                title="停止当前服务端后台提炼（已完成片段会保留断点）"
                              >
                                <Stop size={13} weight="fill" />
                                <span>停止后台提炼</span>
                              </button>
                            ) : (
                              <button
                                type="button"
                                className="btn btn--ghost"
                                onClick={() => openSynthesizer(ds)}
                                title="反向提炼为主旨+角色卡+细纲→正文 SFT（支持关闭窗口后台运行与断点续传）"
                              >
                                <MagicWand size={14} />
                                <span>
                                  {synthRunning && synthTargets.some((t) => t.id === ds.id)
                                    ? '查看进度'
                                    : checkpoints[ds.id]
                                      ? '继续提炼'
                                      : '提炼 SFT'}
                                </span>
                              </button>
                            )
                          )}
                          <button
                            type="button"
                            className="btn"
                            onClick={() => onStartTrainingWithDataset(ds.id)}
                          >
                            <span>去训练</span>
                            <ArrowRight size={13} />
                          </button>
                          {(ds.isOwner || isAdmin) && (
                            <button
                              type="button"
                              className="icon-btn"
                              onClick={() => handleDelete(ds)}
                              aria-label={`删除 ${ds.name}`}
                              title={ds.isOwner ? '删除数据集' : '管理员删除数据集'}
                            >
                              <Trash size={14} />
                            </button>
                          )}
                        </div>
                      </div>

                      <div className="row-item-meta">
                        <strong>{datasetClass(ds)}</strong>
                        {(ds.format==='text_cpt' && !ds.preview?.[0]?.edda || ds.proofRevision) &&
                          <button type="button" className="link-btn" onClick={()=>setProofDs(ds)}>
                            {ds.proofRevision?'校订记录':'错字与 OCR 校对'}
                          </button>}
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

                      {ds.tags && ds.tags.length > 0 && (
                        <div className="ds-tag-row">
                          {ds.tags.map((t) => (
                            <button
                              key={t}
                              type="button"
                              className={`ds-tag ${activeTagFilter === t ? 'is-active' : ''}`}
                              onClick={() => setActiveTagFilter(activeTagFilter === t ? 'ALL' : t)}
                              title={`按标签「${t}」筛选`}
                            >
                              <Tag size={10} />
                              <span>{t}</span>
                            </button>
                          ))}
                        </div>
                      )}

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

      {proofDs && <ProofDrawer source={proofDs} datasets={datasets} close={()=>setProofDs(null)}
        refresh={()=>void loadDatasets(true)} />}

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
                  {viewerDs.tags?.length ? ` · 标签：${viewerDs.tags.join(' / ')}` : ''}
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

      {/* Slide-over Reverse-Outline Memory-Aligned SFT Synthesizer Drawer (Single & Batch) */}
      {synthDrawerOpen && synthTargets.length > 0 && (
        <>
          <div
            className="inspector-backdrop"
            onClick={closeSynthDrawer}
            aria-hidden="true"
          />
          <aside className="inspector-drawer inspector-drawer--wide" aria-label="AI 反向提炼 SFT">
            <div className="drawer-header">
              <div>
                <h2 className="drawer-title">
                  {synthTargets.length > 1
                    ? `批量 AI 反向提炼 SFT（${synthTargets.length} 份）`
                    : migrating ? '迁移与重建 SFT' : 'AI 反向提炼为 SFT'}
                </h2>
                <span className="panel-meta">
                  {synthTargets.length > 1
                    ? `已选 ${synthTargets.length} 份纯文本语料 · 共 ${synthTargets
                        .reduce((acc, d) => acc + d.sampleCount, 0)
                        .toLocaleString()} 段`
                    : `源语料：${synthTargets[0].name}（${synthTargets[0].sampleCount} 条）`}
                </span>
              </div>
              <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                {synthRunning && (
                  <button
                    type="button"
                    className="btn btn--ghost"
                    style={{ height: 28, padding: '0 10px', fontSize: 12 }}
                    onClick={closeSynthDrawer}
                    title="收起窗口，提炼任务在后台继续运行不丢进度"
                  >
                    后台运行
                  </button>
                )}
                <button
                  type="button"
                  className="icon-btn"
                  onClick={closeSynthDrawer}
                  aria-label={synthRunning ? '收起到后台' : '关闭'}
                  title={synthRunning ? '收起到后台继续提炼' : '关闭窗口'}
                >
                  <X size={15} />
                </button>
              </div>
            </div>

            {migration ? (
              <div className="subpanel form-stack">
                <strong>已检查 {migration.total} 条，保留原数据集</strong>
                <span>改写可复用 {migration.reuse}　待补提 {migration.repair}　创作 {migration.creative}　细纲 {migration.outline}　回放 {migration.replay}</span>
                <span>未匹配 {migration.unmatched}　异常 {migration.invalid}。这些样本留在原数据集，不调用编辑脑。</span>
                <p className="field-hint">{Object.entries(migration.reasons).map(([k,v])=>k+' '+v).join('　')}</p>
                <label className="check-pill">
                  <input type="checkbox" checked={repairPlots} onChange={e=>setRepairPlots(e.target.checked)} disabled={synthRunning} />
                  补提炼可定位的不合格段和重切后缺少草稿的片段（可能产生费用）
                </label>
                <p className="field-hint">默认只复用已有剧情，按当前模板和预算生成新数据集。已保存的剧情独立于断点。</p>
              </div>
            ) : <>
            <p className="field-hint">原文保留为监督答案。每段剧情独立保存，换模板或上限可复用，清除断点不影响剧情资料。</p>
            <div className="field-group" style={{ marginBottom: 10 }}>
              <label className="field-label">反推构造范式</label>
              <div className="segmented">
                <button
                  type="button"
                  className={`segmented-item ${synthMode === 'style_rewrite' ? 'is-active' : ''}`}
                  disabled={synthRunning}
                  onClick={() => {
                    setSynthMode('style_rewrite');
                    if (synthTargets.length === 1) {
                      setSynthOutputName(`${synthTargets[0].name}-StyleRewrite-SFT`);
                    }
                  }}
                >
                  方案 A：同构文风改写（推荐 · 根治复读与掉逻辑）
                </button>
                <button
                  type="button"
                  className={`segmented-item ${synthMode === 'outline_prose' ? 'is-active' : ''}`}
                  disabled={synthRunning}
                  onClick={() => {
                    setSynthMode('outline_prose');
                    if (synthTargets.length === 1) {
                      setSynthOutputName(`${synthTargets[0].name}-Outline-SFT`);
                    }
                  }}
                >
                  方案 B：记忆对齐细纲直写
                </button>
              </div>
              <p className="field-hint" style={{ marginTop: 4 }}>
                {synthMode === 'style_rewrite'
                  ? '编辑脑提炼本段事件和停笔动作。原文用作答案，前文、草稿、人称、字数和停笔要求与写作页共用模板。'
                  : '反推主旨、角色、细纲与前情账本（已修复跨章串台、主旨覆盖与 JSON 静默降级）。'}
              </p>
            </div>

            </>}
            <div className="form-row-2">
              <label className="field-group">
                <span className="field-label">训练底座与官方分词器</span>
                <input className="minimal-input" value={synthModel} disabled={synthRunning}
                  onChange={e=>setSynthModel(e.target.value)} />
              </label>
              <label className="field-group">
                <span className="field-label">完整样本上限 cutoff_len</span>
                <input className="minimal-input mono" type="number" min={256} max={16384} step={1}
                  value={synthCutoff} disabled={synthRunning} onChange={e=>setSynthCutoff(e.target.value)} />
              </label>
            </div>
            <p className="field-hint">按完整对话和结束标记计数，关闭思考。超限先缩短衔接，再沿自然边界重拆原文并分别提炼。更换上限、分词器或模板会重新计量，合格剧情继续复用。</p>
            {synthTargets.some((t) => checkpoints[t.id]) && (
              <div className="subpanel" style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                <div className="field-label-row">
                  <label className="check-pill" style={{ display: 'inline-flex' }}>
                    <input
                      type="checkbox"
                      checked={synthResume}
                      disabled={synthRunning}
                      onChange={(e) => setSynthResume(e.target.checked)}
                    />
                    <span>
                      自动断点续传（
                      {synthTargets
                        .filter((t) => checkpoints[t.id])
                        .map((t) => `${t.name} 已存 ${checkpoints[t.id].completedCount}/${checkpoints[t.id].totalTarget} 段`)
                        .join('；')}
                      ）
                    </span>
                  </label>
                  <button
                    type="button"
                    className="link-btn"
                    disabled={synthRunning}
                    onClick={handleClearTargetCheckpoints}
                  >
                    清空旧断点
                  </button>
                </div>
              </div>
            )}

            {synthTargets.length > 1 && (
              <div className="ds-synth-queue">
                {synthTargets.map((item, idx) => {
                  const st = synthItemStatuses[item.id] || { state: 'pending' };
                  return (
                    <div key={item.id} className="ds-synth-queue-row">
                      <span className="ds-synth-queue-name">
                        {idx + 1}. {item.name}
                      </span>
                      <span
                        className={`ds-synth-status ds-synth-status--${st.state} mono`}
                        title={st.error || ''}
                      >
                        {st.state === 'pending'
                          ? `等待中 (${Math.min(synthMaxSamples, item.sampleCount)} 段)`
                          : st.state === 'running'
                            ? `提炼中 ${st.current || 0}/${st.total || 0}`
                            : st.state === 'done'
                              ? `已完成 (${st.current || 0} 条)`
                              : '失败'}
                      </span>
                    </div>
                  );
                })}
              </div>
            )}

            {synthError && (
              <div className="error-card" role="alert">
                <div style={{ display: 'flex', gap: 8 }}>
                  <WarningCircle size={16} style={{ color: 'var(--status-error)', flexShrink: 0, marginTop: 2 }} />
                  <span>{synthError}</span>
                </div>
              </div>
            )}

            <form className="form-stack" onSubmit={handleRunSynthesize}>
              {synthTargets.length === 1 ? (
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
              ) : (
                <div className="field-group">
                  <label className="field-label" htmlFor="sy-suffix">
                    批量输出名称后缀（每份自动命名为「原名称 + 后缀」）
                  </label>
                  <input
                    id="sy-suffix"
                    className="minimal-input"
                    value={synthNameSuffix}
                    onChange={(e) => setSynthNameSuffix(e.target.value)}
                    placeholder="-SFT"
                    disabled={synthRunning}
                  />
                </div>
              )}

              <div className="field-group">
                <label className="field-label" htmlFor="sy-tags">
                  为新生成的 SFT 统一追加标签（可选，自动继承原语料标签）
                </label>
                <input
                  id="sy-tags"
                  className="minimal-input"
                  value={synthExtraTagsInput}
                  onChange={(e) => setSynthExtraTagsInput(e.target.value)}
                  placeholder="例如：SFT, 第一批"
                  disabled={synthRunning}
                />
              </div>

              {!migrating && <>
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
                    目标文风标签（选填，建议简短统一；留空则无条件迁移）
                  </label>
                  <input
                    id="sy-style"
                    className="minimal-input"
                    value={synthStyleHint}
                    onChange={(e) => setSynthStyleHint(e.target.value)}
                    placeholder="例：刘慈欣硬科幻（写作时输同名即可触发，不输也生效）"
                    disabled={synthRunning}
                  />
                </div>
                <div className="field-group">
                  <label className="field-label" htmlFor="sy-max">
                    {synthTargets.length > 1 ? '每份最多选取原段（1–2000，重拆后可能更多）' : '本次最多选取原段（1–2000，重拆后可能更多）'}
                  </label>
                  <input
                    id="sy-max"
                    type="number"
                    min={1}
                    max={2000}
                    className="minimal-input mono"
                    value={synthMaxSamples}
                    onChange={(e) => setSynthMaxSamples(Math.max(1, Math.min(2000, Number(e.target.value) || 120)))}
                    disabled={synthRunning}
                  />
                </div>
              </div>

              <div className="form-row-2">
                <div className="field-group">
                  <label className="field-label" htmlFor="sy-qfloor">
                    DeepSeek 场景去水阈值（1–5 分，低于此分自动过滤）
                  </label>
                  <input
                    id="sy-qfloor"
                    type="number"
                    min={1}
                    max={5}
                    className="minimal-input mono"
                    value={synthMinQuality}
                    onChange={(e) => setSynthMinQuality(Math.max(1, Math.min(5, Number(e.target.value) || 3)))}
                    disabled={synthRunning}
                  />
                </div>
                <div className="field-group" style={{ justifyContent: 'flex-end' }}>
                  <label className="check-pill" style={{ display: 'flex', height: 34, alignItems: 'center' }}>
                    <input
                      type="checkbox"
                      checked={synthMixReplay}
                      disabled={synthRunning}
                      onChange={(e) => setSynthMixReplay(e.target.checked)}
                    />
                    <span>自动混入约 20% 中文逻辑/多轮防遗忘回放样本</span>
                  </label>
                </div>
              </div>

              </>}
              {(!migrating || repairPlots) && <>
              <div className="field-group">
                <label className="field-label">反向提炼所用模型通道</label>
                <div className="segmented">
                  <button
                    type="button"
                    className={`segmented-item ${synthProvider === 'editor_api' ? 'is-active' : ''}`}
                    onClick={() => setSynthProvider('editor_api')}
                    disabled={synthRunning}
                  >
                    {editorBrain?.ready ? `编辑脑 API (${editorBrain.model})` : '已配置编辑脑 (DeepSeek)'}
                  </button>
                  <button
                    type="button"
                    className={`segmented-item ${synthProvider === 'worker' ? 'is-active' : ''}`}
                    onClick={() => setSynthProvider('worker')}
                    disabled={synthRunning}
                  >
                    本地推理节点
                  </button>
                  <button
                    type="button"
                    className={`segmented-item ${synthProvider === 'external' ? 'is-active' : ''}`}
                    onClick={() => setSynthProvider('external')}
                    disabled={synthRunning}
                  >
                    临时自定义 API
                  </button>
                </div>
                {synthProvider === 'editor_api' && !editorBrain?.ready && (
                  <p className="field-hint" style={{ marginTop: 6 }}>
                    尚未在后台配置 DeepSeek API Key，请先到「节点与权限 → 强模型编辑脑 API」保存一次，或切换至「临时自定义 API」。
                  </p>
                )}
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

              </>}
              {synthProgress && (
                <div className="progress-block">
                  <div className="progress-meta">
                    <span>
                      {synthProgress.fileTotal > 1
                        ? `第 ${synthProgress.fileIndex}/${synthProgress.fileTotal} 份 · ${synthProgress.fileName}`
                        : synthProgress.resumedFrom
                          ? `已从第 ${synthProgress.resumedFrom} 段续传，正在逐段落盘…`
                          : '正在逐段提炼并落盘…'}
                    </span>
                    <span className="mono">
                      {synthProgress.current} / {synthProgress.total}
                      {synthProgress.reused !== undefined && ' · 复用 '+synthProgress.reused+' / 新提炼 '+synthProgress.extracted}
                      {synthProgress.keptCount !== undefined
                        ? ` · 保留 ${synthProgress.keptCount} / 滤除 ${(synthProgress.skippedLowQuality || 0) + (synthProgress.skippedFailed || 0)}`
                        : ''}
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

              <div className="toolbar-group">
                <button
                  type="submit"
                  className="btn btn--primary"
                  style={{ flex: 1 }}
                  disabled={synthRunning || ((!migrating || repairPlots) && synthProvider === 'editor_api' && !editorBrain?.ready)}
                >
                  <MagicWand size={14} />
                  <span>
                    {synthRunning
                      ? '正在提炼…'
                      : migrating ? (repairPlots ? '补提异常段并重建' : '只复用已有剧情并重建')
                      : synthTargets.some((t) => checkpoints[t.id]) && synthResume
                        ? synthTargets.length > 1
                          ? `继续批量提炼 ${synthTargets.length} 份`
                          : '从断点继续提炼并入库'
                        : synthTargets.length > 1
                          ? `开始批量提炼 ${synthTargets.length} 份并入库`
                          : '开始反向提炼并入库'}
                  </span>
                </button>
                {synthRunning && (
                  <button
                    type="button"
                    className="btn btn--ghost ds-danger-btn"
                    onClick={handleStopSynthesize}
                  >
                    <Stop size={14} weight="fill" />
                    <span>手动停止（保存进度）</span>
                  </button>
                )}
              </div>
            </form>
          </aside>
        </>
      )}
    </div>
  );
};
