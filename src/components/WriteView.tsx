import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowUp,
  ArrowsClockwise,
  BookOpenText,
  Brain,
  CaretDown,
  CaretRight,
  Check,
  ClockCounterClockwise,
  Copy,
  DownloadSimple,
  MagicWand,
  Plus,
  ShieldCheck,
  SidebarSimple,
  SlidersHorizontal,
  Sparkle,
  Stop,
  Trash,
  Users,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import {
  DEFAULT_BASE_MODEL,
  TARGET_WORD_OPTIONS,
} from '../data/presets';
import { api } from '../lib/api';
import { streamNovelCompletion } from '../lib/stream';
import {
  buildBeatPlannerMessages,
  buildLogicDraftMessages,
  buildManualContinueMessages,
  buildSceneBeatMessages,
  buildStyleRewriteMessages,
  inferNarrativePovFromText,
  parseScenePlan,
  recommendBeatCount,
  splitDraftForStyleRewrite,
  stripSeamOverlap,
} from '../lib/writingFlow';
import type {
  CanonRule,
  CanonRuleCategory,
  Chapter,
  ChapterRoadmapItem,
  CharacterCard,
  CompiledContextResponse,
  ConsistencyIssue,
  DraftSnapshot,
  EditorBrainConfig,
  EpistemicFact,
  ForeshadowingItem,
  ForeshadowingStatus,
  LoraAdapter,
  MemoryDiffProposal,
  ModelsResponse,
  NovelArc,
  NovelSummary,
  NovelWorkMode,
  NovelWorkspace,
  RetrievedSnippet,
  TimelineEvent,
  WritingParams,
} from '../types';

const CANON_CAT_LABEL: Record<CanonRuleCategory, string> = {
  physics: '物理公理',
  world_law: '世界铁律',
  tech_spec: '技术边界',
  taboo: '叙事红线',
  theme: '核心主旨',
};

const FORESHADOW_STATUS_LABEL: Record<ForeshadowingStatus, string> = {
  open: '已埋未收',
  reinforced: '中段呼应',
  resolved: '已回收',
  dropped: '已放弃',
};

const FORESHADOW_STATUS_CYCLE: ForeshadowingStatus[] = ['open', 'reinforced', 'resolved', 'dropped'];

const CRITIC_CATEGORY_LABEL: Record<ConsistencyIssue['category'], string> = {
  theme_forbidden: '主旨 / 禁区',
  ooc: '人设 OOC',
  fact_state: '事实 / 状态穿帮',
  foreshadowing: '伏笔冲突',
  timeline_repeat: '时间线 / 复读',
};

interface WriteViewProps {
  isActive?: boolean;
  modelsData: ModelsResponse | null;
  onRefreshModels: () => void;
  selectedModelId: string;
  onSelectModelId: (id: string) => void;
  onGeneratingChange?: (info: { active: boolean; label: string }) => void;
  showToast: (msg: string) => void;
}

const METHOD_BADGE: Record<string, string> = {
  sft_lora: 'SFT LoRA',
  cpt_lora: 'CPT LoRA',
  dpo_lora: 'DPO LoRA',
  full_ft: '全参 Full-FT',
};

function countProseChars(text: string): number {
  return text.replace(/\s+/g, '').length;
}

function formatTime(ts: number): string {
  const d = new Date(ts);
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

function stripJsonFence(raw: string): string {
  const trimmed = String(raw || '').trim();
  const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenced) return fenced[1].trim();
  const a = trimmed.indexOf('{');
  const b = trimmed.lastIndexOf('}');
  if (a !== -1 && b > a) return trimmed.slice(a, b + 1);
  return trimmed;
}

function formatProseParagraphs(raw: string): string {
  return String(raw || '')
    .replace(/\r\n?/g, '\n')
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean)
    .join('\n\n');
}

function shortModelName(raw: string): string {
  const s = String(raw || '').trim();
  if (!s) return '';
  return s.includes('/') ? s.split('/').pop() || s : s;
}

function resolveModelAttribution(
  modelId: string | undefined,
  modelLabel: string | undefined,
  adapters: LoraAdapter[],
  explicitBaseModel?: string
): { shortName: string; fullLabel: string; baseShort: string } {
  const id = String(modelId || '').trim();
  const label = String(modelLabel || '').trim();
  const matched = id ? adapters.find((a) => a.adapterKey === id) : undefined;
  const baseRaw = explicitBaseModel || matched?.baseModel || '';
  const baseShort = shortModelName(baseRaw);
  const name = label || matched?.name || shortModelName(id) || shortModelName(DEFAULT_BASE_MODEL);
  const isTrainedVariant = Boolean(matched || (baseShort && baseShort !== name));
  const fullLabel = isTrainedVariant && baseShort ? `${name}（底座 ${baseShort}）` : name;
  return { shortName: name, fullLabel, baseShort };
}

export const WriteView: React.FC<WriteViewProps> = ({
  isActive = true,
  modelsData,
  onRefreshModels,
  selectedModelId,
  onSelectModelId,
  onGeneratingChange,
  showToast,
}) => {
  const [loading, setLoading] = useState(true);
  const [novel, setNovel] = useState<NovelWorkspace | null>(null);
  const [novels, setNovels] = useState<NovelSummary[]>([]);
  const [chapters, setChapters] = useState<Chapter[]>([]);
  const [activeChapterId, setActiveChapterId] = useState<string>('');
  const [novelMenuOpen, setNovelMenuOpen] = useState(false);
  const [novelActionBusy, setNovelActionBusy] = useState(false);

  const [params, setParams] = useState<WritingParams>({
    styleId: '',
    customStyle: '',
    targetWords: 2000,
    enableThinking: false,
    temperature: 0.78,
    topP: 0.9,
    topK: 0,
    minP: 0.06,
    repetitionPenalty: 1.0,
    presencePenalty: 0.15,
    dryMultiplier: 0.8,
    loraScale: 0.65,
    twoStageStyleRewrite: true,
    memoryBudgetChars: 2200,
    autoExpand: true,
    includePrevEnding: true,
    enableMemoryRetrieval: true,
  });

  const [compiledContext, setCompiledContext] = useState<CompiledContextResponse | null>(null);
  const [pendingMemoryDiff, setPendingMemoryDiff] = useState<{
    chapterId: string;
    chapterNumber: number;
    contentVersion?: number;
    provider: string;
    model: string;
    diff: MemoryDiffProposal;
  } | null>(null);
  const [applyingMemoryDiff, setApplyingMemoryDiff] = useState(false);
  const [reindexingMemory, setReindexingMemory] = useState(false);
  const memoryBundleSaveTimer = useRef<number | null>(null);

  const [isStreaming, setIsStreaming] = useState(false);
  const [beatProgress, setBeatProgress] = useState<{
    stage: 'planning' | 'writing';
    index: number;
    total: number;
    title: string;
    usedFallback?: boolean;
  } | null>(null);
  const [isSummarizing, setIsSummarizing] = useState(false);
  const [isGeneratingRoadmap, setIsGeneratingRoadmap] = useState(false);
  const [isCritiquing, setIsCritiquing] = useState(false);
  const [editorBrain, setEditorBrain] = useState<EditorBrainConfig | null>(null);
  const [fixingIssueId, setFixingIssueId] = useState<string | null>(null);
  const [criticResult, setCriticResult] = useState<{
    chapterId: string;
    ok: boolean;
    summary: string;
    issues: ConsistencyIssue[];
    checkedAt: number;
  } | null>(null);
  const [switchingModel, setSwitchingModel] = useState(false);
  const [liveTokens, setLiveTokens] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lastRetrieved, setLastRetrieved] = useState<RetrievedSnippet[]>([]);

  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [memoryTab, setMemoryTab] = useState<'theme' | 'roadmap' | 'chars' | 'foreshadow' | 'ledger'>('theme');
  const [expandedRoadmapNum, setExpandedRoadmapNum] = useState<number | null>(1);
  const [thinkingOpen, setThinkingOpen] = useState(true);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [customBaseInput, setCustomBaseInput] = useState('');
  const [styleInputOpen, setStyleInputOpen] = useState(false);
  const [lengthMenuOpen, setLengthMenuOpen] = useState(false);
  const [copied, setCopied] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const lastWritePromptRef = useRef<Record<string, string>>({});
  const archivingChapterIdsRef = useRef<Set<string>>(new Set());
  const readerScrollRef = useRef<HTMLDivElement | null>(null);
  const modelMenuRef = useRef<HTMLDivElement | null>(null);
  const lengthMenuRef = useRef<HTMLDivElement | null>(null);
  const novelMenuRef = useRef<HTMLDivElement | null>(null);
  const bookTitleRef = useRef<HTMLInputElement | null>(null);
  const promptRef = useRef<HTMLTextAreaElement | null>(null);

  const novelSaveTimer = useRef<number | null>(null);
  const chapterSaveTimer = useRef<number | null>(null);
  const pendingNovelRef = useRef<NovelWorkspace | null>(null);
  const pendingChapterRef = useRef<Chapter | null>(null);

  const applyWorkspacePayload = useCallback(
    (res: { novel: NovelWorkspace; chapters: Chapter[]; novels?: NovelSummary[] }) => {
      setNovel(res.novel);
      setChapters(res.chapters);
      if (Array.isArray(res.novels)) setNovels(res.novels);
      const firstCh = res.chapters[0] || null;
      setActiveChapterId(firstCh ? firstCh.id : '');
      setExpandedRoadmapNum(firstCh ? firstCh.number : 1);
      if (res.novel.workMode === 'short') {
        setMemoryTab((prev) => (prev === 'chars' ? 'chars' : 'theme'));
      }
      setCriticResult(null);
      setLastRetrieved([]);
      setErrorMsg(null);
      if (firstCh) {
        const legacyPresetIds = new Set([
          'minimal-cold',
          'classic-literary',
          'suspense-noir',
          'poetic-lyrical',
          'webnovel-brisk',
          'lora-native',
        ]);
        const restoredCustom =
          firstCh.styleId === 'custom' && firstCh.styleLabel && !legacyPresetIds.has(firstCh.styleId)
            ? firstCh.styleLabel.trim()
            : '';
        setParams((prev) => ({
          ...prev,
          styleId: restoredCustom ? 'custom' : '',
          customStyle: restoredCustom,
          targetWords: firstCh.targetWords || prev.targetWords,
        }));
      }
      try {
        localStorage.setItem('edda_active_novel_id', res.novel.id);
      } catch {
        // ignore storage quota errors
      }
    },
    []
  );

  useEffect(() => {
    let alive = true;
    let savedNovelId: string | undefined;
    try {
      savedNovelId = localStorage.getItem('edda_active_novel_id') || undefined;
    } catch {
      savedNovelId = undefined;
    }
    api
      .workspace(savedNovelId)
      .then((res) => {
        if (!alive) return;
        applyWorkspacePayload(res);
      })
      .catch((err) => {
        if (alive) setErrorMsg(err?.message || '加载文稿失败');
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    api
      .editorStatus()
      .then((res) => {
        if (alive) setEditorBrain(res.editorBrain);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [applyWorkspacePayload]);

  useEffect(() => {
    if (!novel) return;
    const totalChars = chapters.reduce((sum, ch) => sum + countProseChars(ch.content), 0);
    setNovels((prev) => {
      if (!prev.some((n) => n.id === novel.id)) return prev;
      return prev.map((n) =>
        n.id === novel.id
          ? {
              ...n,
              title: novel.title || (novel.workMode === 'short' ? '未命名短篇' : '未命名长篇'),
              workMode: novel.workMode || 'long',
              chapterCount: chapters.length,
              totalChars,
              updatedAt: Math.max(n.updatedAt, novel.updatedAt || 0),
            }
          : n
      );
    });
  }, [novel?.id, novel?.title, novel?.workMode, novel?.updatedAt, chapters]);

  const isActiveRef = useRef(isActive);
  isActiveRef.current = isActive;

  useEffect(() => {
    if (!onGeneratingChange) return;
    if (!isStreaming) {
      onGeneratingChange({ active: false, label: '' });
      return;
    }
    const label = beatProgress
      ? `正在后台生成：${beatProgress.title} (${beatProgress.index}/${beatProgress.total})`
      : '写作模型正在后台生成中';
    onGeneratingChange({ active: true, label });
  }, [isStreaming, beatProgress, onGeneratingChange]);

  useEffect(() => {
    if (isActive && isStreaming && readerScrollRef.current) {
      const el = readerScrollRef.current;
      el.scrollTop = el.scrollHeight;
    }
  }, [isActive, isStreaming]);

  useEffect(() => {
    if (!isActive) return;
    const onMouseDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (modelMenuOpen && modelMenuRef.current && !modelMenuRef.current.contains(target)) {
        setModelMenuOpen(false);
      }
      if (lengthMenuOpen && lengthMenuRef.current && !lengthMenuRef.current.contains(target)) {
        setLengthMenuOpen(false);
      }
      if (novelMenuOpen && novelMenuRef.current && !novelMenuRef.current.contains(target)) {
        setNovelMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setModelMenuOpen(false);
        setLengthMenuOpen(false);
        setNovelMenuOpen(false);
        setInspectorOpen(false);
        setMobileSidebarOpen(false);
      }
    };
    document.addEventListener('mousedown', onMouseDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onMouseDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [isActive, modelMenuOpen, lengthMenuOpen, novelMenuOpen]);

  const activeChapter = useMemo(
    () => chapters.find((c) => c.id === activeChapterId) || chapters[0] || null,
    [chapters, activeChapterId]
  );

  const activeChapterIndex = useMemo(
    () => chapters.findIndex((c) => c.id === activeChapter?.id),
    [chapters, activeChapter]
  );

  const prevChapter = useMemo(
    () => (activeChapterIndex > 0 ? chapters[activeChapterIndex - 1] : null),
    [chapters, activeChapterIndex]
  );

  const earlierChaptersWithLedger = useMemo(
    () =>
      chapters.filter(
        (c) =>
          activeChapter &&
          c.number < activeChapter.number &&
          (c.summary?.trim() || c.foreshadowing?.trim())
      ),
    [chapters, activeChapter]
  );

  const flushPendingSaves = useCallback(async () => {
    const tasks: Promise<unknown>[] = [];
    if (novelSaveTimer.current) {
      window.clearTimeout(novelSaveTimer.current);
      novelSaveTimer.current = null;
    }
    if (pendingNovelRef.current) {
      const n = pendingNovelRef.current;
      pendingNovelRef.current = null;
      tasks.push(api.updateNovel(n.id, n).catch(() => {}));
    }
    if (chapterSaveTimer.current) {
      window.clearTimeout(chapterSaveTimer.current);
      chapterSaveTimer.current = null;
    }
    if (pendingChapterRef.current) {
      const ch = pendingChapterRef.current;
      pendingChapterRef.current = null;
      tasks.push(api.updateChapter(ch.id, ch).catch(() => {}));
    }
    if (tasks.length > 0) await Promise.all(tasks);
  }, []);

  const scheduleNovelSave = useCallback((nextNovel: NovelWorkspace) => {
    pendingNovelRef.current = nextNovel;
    if (novelSaveTimer.current) window.clearTimeout(novelSaveTimer.current);
    novelSaveTimer.current = window.setTimeout(() => {
      const target = pendingNovelRef.current;
      pendingNovelRef.current = null;
      novelSaveTimer.current = null;
      if (target) api.updateNovel(target.id, target).catch(() => {});
    }, 450);
  }, []);

  const scheduleChapterSave = useCallback((chapter: Chapter, immediate = false) => {
    pendingChapterRef.current = chapter;
    if (chapterSaveTimer.current) window.clearTimeout(chapterSaveTimer.current);
    const run = () => {
      const target = pendingChapterRef.current;
      pendingChapterRef.current = null;
      chapterSaveTimer.current = null;
      if (target) api.updateChapter(target.id, target).catch(() => {});
    };
    if (immediate) run();
    else chapterSaveTimer.current = window.setTimeout(run, 450);
  }, []);

  const updateNovelField = (patch: Partial<NovelWorkspace>) => {
    if (!novel) return;
    const next = { ...novel, ...patch, updatedAt: Date.now() };
    setNovel(next);
    scheduleNovelSave(next);
  };

  const updateNovelMemoryBundle = (
    patch: Partial<Pick<NovelWorkspace, 'canonRules' | 'arcs' | 'epistemicFacts' | 'timelineEvents'>>
  ) => {
    if (!novel) return;
    const next: NovelWorkspace = { ...novel, ...patch, updatedAt: Date.now() };
    setNovel(next);
    if (memoryBundleSaveTimer.current) window.clearTimeout(memoryBundleSaveTimer.current);
    const targetNovelId = next.id;
    const payload = {
      canonRules: next.canonRules || [],
      arcs: next.arcs || [],
      epistemicFacts: next.epistemicFacts || [],
      timelineEvents: next.timelineEvents || [],
    };
    memoryBundleSaveTimer.current = window.setTimeout(() => {
      memoryBundleSaveTimer.current = null;
      api.saveNovelMemory(targetNovelId, payload).catch(() => {});
    }, 450);
  };

  const handleAddCanonRule = () => {
    if (!novel) return;
    const next: CanonRule = {
      id: `rule_${Date.now().toString(36)}`,
      category: 'physics',
      title: '',
      content: '',
      keywords: '',
      isLocked: true,
      priority: 8,
    };
    updateNovelMemoryBundle({ canonRules: [next, ...(novel.canonRules || [])] });
  };

  const handleUpdateCanonRule = (id: string, patch: Partial<CanonRule>) => {
    if (!novel) return;
    updateNovelMemoryBundle({
      canonRules: (novel.canonRules || []).map((r) => (r.id === id ? { ...r, ...patch } : r)),
    });
  };

  const handleDeleteCanonRule = (id: string) => {
    if (!novel) return;
    updateNovelMemoryBundle({
      canonRules: (novel.canonRules || []).filter((r) => r.id !== id),
    });
  };

  const handleAddArc = () => {
    if (!novel) return;
    const list = novel.arcs || [];
    const nextNum = list.length + 1;
    const startCh = list.length > 0 ? Math.max(...list.map((a) => a.endChapter)) + 1 : 1;
    const nextArc: NovelArc = {
      id: `arc_${Date.now().toString(36)}`,
      arcNumber: nextNum,
      title: `第${nextNum}幕`,
      startChapter: startCh,
      endChapter: startCh + 4,
      goal: '',
      summary: '',
      status: 'planned',
    };
    updateNovelMemoryBundle({ arcs: [...list, nextArc] });
  };

  const handleUpdateArc = (id: string, patch: Partial<NovelArc>) => {
    if (!novel) return;
    updateNovelMemoryBundle({
      arcs: (novel.arcs || []).map((a) => (a.id === id ? { ...a, ...patch } : a)),
    });
  };

  const handleDeleteArc = (id: string) => {
    if (!novel) return;
    updateNovelMemoryBundle({
      arcs: (novel.arcs || []).filter((a) => a.id !== id),
    });
  };

  const handleAddEpistemicFact = () => {
    if (!novel) return;
    const nextFact: EpistemicFact = {
      id: `epi_${Date.now().toString(36)}`,
      factKey: '',
      factSummary: '',
      introducedChapter: activeChapter?.number || 1,
      knownBy: [],
      unknownBy: [],
      status: 'active',
    };
    updateNovelMemoryBundle({ epistemicFacts: [nextFact, ...(novel.epistemicFacts || [])] });
  };

  const handleUpdateEpistemicFact = (id: string, patch: Partial<EpistemicFact>) => {
    if (!novel) return;
    updateNovelMemoryBundle({
      epistemicFacts: (novel.epistemicFacts || []).map((f) => (f.id === id ? { ...f, ...patch } : f)),
    });
  };

  const handleDeleteEpistemicFact = (id: string) => {
    if (!novel) return;
    updateNovelMemoryBundle({
      epistemicFacts: (novel.epistemicFacts || []).filter((f) => f.id !== id),
    });
  };

  const handleAddTimelineEvent = () => {
    if (!novel) return;
    const nextEv: TimelineEvent = {
      id: `tl_${Date.now().toString(36)}`,
      chapterNumber: activeChapter?.number || 1,
      storyTime: '',
      location: '',
      summary: '',
      involvedChars: [],
      keyItems: [],
    };
    updateNovelMemoryBundle({ timelineEvents: [...(novel.timelineEvents || []), nextEv] });
  };

  const handleUpdateTimelineEvent = (id: string, patch: Partial<TimelineEvent>) => {
    if (!novel) return;
    updateNovelMemoryBundle({
      timelineEvents: (novel.timelineEvents || []).map((ev) => (ev.id === id ? { ...ev, ...patch } : ev)),
    });
  };

  const handleDeleteTimelineEvent = (id: string) => {
    if (!novel) return;
    updateNovelMemoryBundle({
      timelineEvents: (novel.timelineEvents || []).filter((ev) => ev.id !== id),
    });
  };

  const handleReindexNovelMemory = async () => {
    if (!novel || reindexingMemory) return;
    setReindexingMemory(true);
    try {
      const res = await api.indexNovelMemory(novel.id);
      setNovel((prev) => (prev ? { ...prev, chunkStats: res.chunkStats } : prev));
      showToast(
        `已完成 L3 记忆建库：共 ${res.chunkStats.totalChunks} 个历史块（其中 ${res.chunkStats.embeddedChunks} 块已向量化）`
      );
    } catch (err: any) {
      showToast(err?.message || '重建记忆索引失败');
    } finally {
      setReindexingMemory(false);
    }
  };

  const updateActiveChapter = useCallback(
    (patch: Partial<Chapter>, saveImmediately = false) => {
      if (!activeChapter) return;
      let updated: Chapter | null = null;
      setChapters((prev) =>
        prev.map((ch) => {
          if (ch.id !== activeChapter.id) return ch;
          updated = { ...ch, ...patch, updatedAt: Date.now() };
          return updated;
        })
      );
      if (updated) scheduleChapterSave(updated, saveImmediately);
    },
    [activeChapter, scheduleChapterSave]
  );

  const activeBaseModel = modelsData?.baseModel || modelsData?.defaultBaseModel || DEFAULT_BASE_MODEL;
  const allTrainedModels = useMemo(() => modelsData?.adapters || [], [modelsData]);

  const selectedAdapter = useMemo(
    () => allTrainedModels.find((a) => a.adapterKey === selectedModelId) || null,
    [allTrainedModels, selectedModelId]
  );

  const currentModelDisplay = useMemo(() => {
    if (selectedAdapter) {
      return {
        id: selectedAdapter.adapterKey,
        label: selectedAdapter.name,
        badge: `${selectedAdapter.ownerName} · ${METHOD_BADGE[selectedAdapter.trainMethod] || selectedAdapter.trainMethod}`,
        kind: selectedAdapter.artifactType === 'full' ? ('full' as const) : ('lora' as const),
        compatibleOnline: selectedAdapter.compatibleOnline,
        baseModel: selectedAdapter.baseModel,
      };
    }
    const baseId = selectedModelId || activeBaseModel;
    const onlineMatch = Boolean(
      modelsData?.inferenceWorkers?.some((w) => !w.activeModelKey && w.baseModel === baseId && w.status !== 'training')
    );
    return {
      id: baseId,
      label: baseId.split('/').pop() || baseId,
      badge: 'Base',
      kind: 'base' as const,
      compatibleOnline: onlineMatch,
      baseModel: baseId,
    };
  }, [selectedAdapter, selectedModelId, activeBaseModel, modelsData]);

  const requestModelHotSwitch = async (payload: { baseModel?: string; adapterKey?: string; label: string }) => {
    if (switchingModel) return;
    if (
      !window.confirm(
        `当前在线推理卡未加载「${payload.label}」。是否让空闲推理卡自动卸载当前模型并切换加载？（约需 20–60 秒，正在生成时不会被打断）`
      )
    ) {
      return;
    }
    setSwitchingModel(true);
    try {
      const res = await api.switchWorkerModel({
        baseModel: payload.baseModel,
        adapterKey: payload.adapterKey,
      });
      showToast(`已通知节点 ${res.workerName} 开始切换至 ${payload.label}，加载完成后会自动提示`);
      onRefreshModels();
    } catch (err: any) {
      showToast(err?.message || '触发模型切换失败');
    } finally {
      setSwitchingModel(false);
    }
  };

  const handlePickTrainedModel = (ad: LoraAdapter) => {
    onSelectModelId(ad.adapterKey);
    setModelMenuOpen(false);
    setParams((p) => ({
      ...p,
      enableThinking: false,
    }));
    showToast(
      editorBrain?.ready
        ? `已选「${ad.name}」：已默认关闭思考，支持「方案A 两阶段」写作（文风可填与 SFT 提炼一致的标签，或直接留空）`
        : `已选「${ad.name}」：已默认关闭思考，文风可按需填写或留空`
    );
    if (!ad.compatibleOnline && modelsData?.anyWorkerConnected) {
      requestModelHotSwitch({
        adapterKey: ad.adapterKey,
        label: `${ad.name} (${ad.artifactType === 'full' ? '全参' : ad.baseModel})`,
      });
    }
  };

  const handlePickBaseModel = (baseId: string) => {
    const clean = baseId.trim();
    if (!clean) return;
    onSelectModelId(clean);
    setModelMenuOpen(false);
    setCustomBaseInput('');
    const alreadyLoaded = Boolean(
      modelsData?.inferenceWorkers?.some((w) => !w.activeModelKey && w.baseModel === clean)
    );
    if (!alreadyLoaded && modelsData?.anyWorkerConnected) {
      requestModelHotSwitch({ baseModel: clean, label: clean });
    }
  };

  // Character card CRUD helpers
  const handleAddCharacterCard = () => {
    if (!novel) return;
    const nextCard: CharacterCard = {
      id: `char_${Date.now().toString(36)}`,
      name: '',
      coreTraits: '',
      speechStyle: '',
      currentState: '',
      relationships: '',
    };
    updateNovelField({ characterCards: [...(novel.characterCards || []), nextCard] });
  };

  const handleUpdateCharacterCard = (id: string, patch: Partial<CharacterCard>) => {
    if (!novel) return;
    updateNovelField({
      characterCards: (novel.characterCards || []).map((c) => (c.id === id ? { ...c, ...patch } : c)),
    });
  };

  const handleDeleteCharacterCard = (id: string) => {
    if (!novel) return;
    updateNovelField({
      characterCards: (novel.characterCards || []).filter((c) => c.id !== id),
    });
  };

  // 10-Chapter Roadmap CRUD & AI Generator
  const handleInitTenChapterRoadmap = () => {
    if (!novel) return;
    const existing = new Map((novel.roadmap || []).map((r) => [r.chapterNumber, r]));
    const next: ChapterRoadmapItem[] = [];
    for (let n = 1; n <= 10; n++) {
      next.push(
        existing.get(n) || {
          chapterNumber: n,
          title: '',
          goal: '',
          forbidden: '',
          cast: [],
          status: 'planned',
        }
      );
    }
    updateNovelField({ roadmap: next });
    setExpandedRoadmapNum(activeChapter?.number || 1);
    showToast('已初始化 10 章分章路线图框架');
  };

  const handleUpdateRoadmapItem = (chapterNumber: number, patch: Partial<ChapterRoadmapItem>) => {
    if (!novel) return;
    const list = [...(novel.roadmap || [])];
    const idx = list.findIndex((r) => r.chapterNumber === chapterNumber);
    if (idx !== -1) {
      list[idx] = { ...list[idx], ...patch };
    } else {
      list.push({
        chapterNumber,
        title: '',
        goal: '',
        forbidden: '',
        cast: [],
        status: 'planned',
        ...patch,
      });
      list.sort((a, b) => a.chapterNumber - b.chapterNumber);
    }
    updateNovelField({ roadmap: list });
  };

  const handleAddRoadmapSlot = () => {
    if (!novel) return;
    const list = novel.roadmap || [];
    const nextNum = list.length > 0 ? Math.max(...list.map((r) => r.chapterNumber)) + 1 : 1;
    updateNovelField({
      roadmap: [
        ...list,
        { chapterNumber: nextNum, title: '', goal: '', forbidden: '', cast: [], status: 'planned' },
      ],
    });
    setExpandedRoadmapNum(nextNum);
  };

  const handleGenerateRoadmapAI = async () => {
    if (!novel || isStreaming || isGeneratingRoadmap) return;
    const maxArcEnd = (novel.arcs || []).reduce((m, a) => Math.max(m, Number(a.endChapter) || 0), 0);
    const estFrom50k = Math.round(50000 / Math.max(1500, Math.min(4500, params.targetWords || 2500)));
    const plannedChapters = Math.max(
      10,
      Math.min(
        30,
        maxArcEnd || ((novel.roadmap || []).length >= 10 ? (novel.roadmap || []).length : 0) || Math.max(chapters.length, estFrom50k)
      )
    );
    if (!novel.theme?.trim() && !novel.worldSetting?.trim() && !(novel.characterCards || []).some((c) => c.name.trim())) {
      showToast(`请先在「主旨」或「角色」里填写一些全书构想，再让 AI 生成 ${plannedChapters} 章路线图`);
      return;
    }
    setIsGeneratingRoadmap(true);
    try {
      const charBrief = (novel.characterCards || [])
        .filter((c) => c.name.trim())
        .map((c) => `${c.name}（${c.coreTraits || c.currentState || '主角'}）`)
        .join('；');
      const arcBrief = (novel.arcs || [])
        .map((a) => `第${a.arcNumber}幕（第${a.startChapter}-${a.endChapter}章）${a.title}：${a.goal || a.summary}`)
        .join('\n');
      const res = await api.editorComplete({
        messages: [
          {
            role: 'system',
            content:
              `你是中文长篇小说策划编辑。请根据给定的作品主旨、世界观、幕结构和角色卡，规划一份紧凑连贯的 ${plannedChapters} 章分章路线图和 4-7 条跨章伏笔。严格输出合法 JSON（不要 Markdown 解释），结构如下：\n` +
              '{\n' +
              '  "roadmap": [\n' +
              '    {"chapterNumber": 1, "title": "短章名", "goal": "本章核心剧情推进目标(35-65字)", "forbidden": "本章暂不揭露/禁止提前剧透的内容(15-35字)", "cast": ["出场角色名"]}\n' +
              '  ],\n' +
              '  "foreshadowing": [\n' +
              '    {"title": "伏笔短标题", "detail": "埋设细节", "plantedChapter": 1, "targetChapter": 7}\n' +
              '  ]\n' +
              '}',
          },
          {
            role: 'user',
            content:
              `作品名：${novel.title || '未命名长篇'}\n` +
              (novel.theme?.trim() ? `全书主旨与底线：${novel.theme.trim()}\n` : '') +
              (novel.worldSetting?.trim() ? `世界观与基调：${novel.worldSetting.trim()}\n` : '') +
              (arcBrief ? `已规划卷幕结构：\n${arcBrief}\n` : '') +
              (charBrief ? `角色名录：${charBrief}\n` : '') +
              `请输出恰好 ${plannedChapters} 章（chapterNumber 1 到 ${plannedChapters}），保证前后因果递进、第 ${plannedChapters} 章呼应主旨完成终局收束。`,
          },
        ],
        temperature: 0.45,
        maxTokens: Math.min(4096, Math.max(2400, plannedChapters * 180)),
      });

      const parsed = JSON.parse(stripJsonFence(res.content));
      const rawRoadmap: any[] = Array.isArray(parsed?.roadmap) ? parsed.roadmap : [];
      if (rawRoadmap.length === 0) throw new Error('模型未返回有效路线图数组');

      const existingStatus = new Map((novel.roadmap || []).map((r) => [r.chapterNumber, r.status]));
      const nextRoadmap: ChapterRoadmapItem[] = rawRoadmap
        .slice(0, plannedChapters + 2)
        .map((item, idx) => {
          const num = Number(item?.chapterNumber) || idx + 1;
          return {
            chapterNumber: num,
            title: String(item?.title || '').trim(),
            goal: String(item?.goal || '').trim(),
            forbidden: String(item?.forbidden || '').trim(),
            cast: Array.isArray(item?.cast) ? item.cast.map((x: any) => String(x || '').trim()).filter(Boolean) : [],
            status: existingStatus.get(num) || 'planned',
          };
        })
        .sort((a, b) => a.chapterNumber - b.chapterNumber);

      const nextFs = [...(novel.foreshadowingItems || [])];
      const existingTitles = new Set(nextFs.map((f) => f.title.trim()));
      const rawFs: any[] = Array.isArray(parsed?.foreshadowing) ? parsed.foreshadowing : [];
      for (const f of rawFs) {
        const title = String(f?.title || '').trim();
        if (!title || existingTitles.has(title)) continue;
        existingTitles.add(title);
        nextFs.push({
          id: `fs_${Date.now().toString(36)}_${nextFs.length}`,
          title,
          detail: String(f?.detail || '').trim(),
          plantedChapter: Math.max(1, Number(f?.plantedChapter) || 1),
          targetChapter: f?.targetChapter ? Math.max(1, Number(f.targetChapter)) : null,
          status: 'open',
          resolvedChapter: null,
          resolutionNote: '',
        });
      }

      updateNovelField({ roadmap: nextRoadmap, foreshadowingItems: nextFs });
      setExpandedRoadmapNum(activeChapter?.number || 1);
      showToast(`已生成 ${nextRoadmap.length} 章路线图并同步 ${rawFs.length} 条伏笔`);
    } catch (err: any) {
      showToast(`生成路线图失败：${err?.message || '请检查推理节点状态'}`);
    } finally {
      setIsGeneratingRoadmap(false);
    }
  };

  // Foreshadowing State Machine CRUD
  const handleAddForeshadowing = () => {
    if (!novel) return;
    const curNum = activeChapter?.number || 1;
    const item: ForeshadowingItem = {
      id: `fs_${Date.now().toString(36)}`,
      title: '',
      detail: '',
      plantedChapter: curNum,
      targetChapter: Math.min(10, curNum + 3),
      status: 'open',
      resolvedChapter: null,
      resolutionNote: '',
    };
    updateNovelField({ foreshadowingItems: [item, ...(novel.foreshadowingItems || [])] });
  };

  const handleUpdateForeshadowing = (id: string, patch: Partial<ForeshadowingItem>) => {
    if (!novel) return;
    updateNovelField({
      foreshadowingItems: (novel.foreshadowingItems || []).map((f) => (f.id === id ? { ...f, ...patch } : f)),
    });
  };

  const handleCycleForeshadowingStatus = (item: ForeshadowingItem) => {
    const idx = FORESHADOW_STATUS_CYCLE.indexOf(item.status);
    const nextStatus = FORESHADOW_STATUS_CYCLE[(idx + 1) % FORESHADOW_STATUS_CYCLE.length];
    handleUpdateForeshadowing(item.id, {
      status: nextStatus,
      resolvedChapter: nextStatus === 'resolved' ? item.resolvedChapter || activeChapter?.number || 1 : null,
    });
  };

  const handleDeleteForeshadowing = (id: string) => {
    if (!novel) return;
    updateNovelField({
      foreshadowingItems: (novel.foreshadowingItems || []).filter((f) => f.id !== id),
    });
  };

  const maybeAutoArchiveChapter = (ch: Chapter | null, minDeltaChars: number) => {
    if (!novel || novel.workMode === 'short' || !novel.autoArchive || !ch || isStreaming) return;
    const len = countProseChars(ch.content);
    const prevLen = Number(ch.archivedContentLen || 0);
    if (len >= minDeltaChars && len - prevLen >= minDeltaChars) {
      void extractChapterMemory(ch, { silent: true });
    }
  };

  const handleSelectChapter = (nextId: string) => {
    if (activeChapter && activeChapter.id !== nextId) {
      maybeAutoArchiveChapter(activeChapter, 800);
    }
    setActiveChapterId(nextId);
    const nextCh = chapters.find((c) => c.id === nextId);
    if (nextCh) setExpandedRoadmapNum(nextCh.number);
    setMobileSidebarOpen(false);
  };

  const handleCreateNovel = async (targetMode?: NovelWorkMode) => {
    if (novelActionBusy) return;
    if (isStreaming) {
      showToast('请先停止当前生成，再新增文稿');
      return;
    }
    const mode: NovelWorkMode = targetMode || novel?.workMode || 'long';
    setNovelActionBusy(true);
    try {
      await flushPendingSaves();
      const activeStyleLabel = params.customStyle.trim();
      const res = await api.createNovel({
        workMode: mode,
        modelId: currentModelDisplay.id,
        modelLabel: currentModelDisplay.label,
        styleId: activeStyleLabel ? 'custom' : '',
        styleLabel: activeStyleLabel,
        targetWords: params.targetWords,
      });
      applyWorkspacePayload(res);
      setNovelMenuOpen(false);
      setMemoryTab('theme');
      showToast(`已新增${mode === 'short' ? '短篇' : '长篇'}「${res.novel.title}」`);
      window.setTimeout(() => {
        bookTitleRef.current?.focus();
        bookTitleRef.current?.select();
      }, 40);
    } catch (err: any) {
      showToast(err?.message || '新增文稿失败');
    } finally {
      setNovelActionBusy(false);
    }
  };

  const handleToggleWorkMode = (nextMode: NovelWorkMode) => {
    if (!novel || novel.workMode === nextMode) return;
    if (isStreaming) {
      showToast('请先停止当前生成，再切换创作模式');
      return;
    }
    updateNovelField({ workMode: nextMode });
    if (nextMode === 'short' && (memoryTab === 'roadmap' || memoryTab === 'foreshadow' || memoryTab === 'ledger')) {
      setMemoryTab('theme');
    }
    showToast(nextMode === 'short' ? '已切换为短篇小说模式（单篇完整写作，无需分章）' : '已切换为长篇连载模式（分章目录 + 四层记忆）');
  };

  const handleSwitchNovel = async (targetId: string) => {
    if (targetId === novel?.id) {
      setNovelMenuOpen(false);
      return;
    }
    if (novelActionBusy) return;
    if (isStreaming) {
      showToast('请先停止当前生成，再切换文稿');
      return;
    }
    setNovelActionBusy(true);
    try {
      await flushPendingSaves();
      const res = await api.workspace(targetId);
      applyWorkspacePayload(res);
      setNovelMenuOpen(false);
      setMobileSidebarOpen(false);
      showToast(`已切换至「${res.novel.title}」`);
    } catch (err: any) {
      showToast(err?.message || '切换文稿失败');
    } finally {
      setNovelActionBusy(false);
    }
  };

  const handleDeleteNovel = async (targetId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    if (novels.length <= 1) {
      showToast('至少保留一部文稿');
      return;
    }
    if (novelActionBusy) return;
    if (isStreaming) {
      showToast('请先停止当前生成，再删除文稿');
      return;
    }
    const target = novels.find((n) => n.id === targetId);
    const title = target?.title || '该文稿';
    const detail = target && target.totalChars > 0 ? `（共 ${target.chapterCount} 章、${target.totalChars} 字）` : '';
    if (!window.confirm(`确定删除文稿「${title}」${detail}吗？删除后将无法恢复。`)) {
      return;
    }
    setNovelActionBusy(true);
    try {
      await flushPendingSaves();
      const res = await api.deleteNovel(targetId);
      if (targetId === novel?.id) {
        applyWorkspacePayload(res);
      } else {
        setNovels(res.novels);
      }
      setNovelMenuOpen(false);
      showToast(`已删除文稿「${title}」`);
    } catch (err: any) {
      showToast(err?.message || '删除文稿失败');
    } finally {
      setNovelActionBusy(false);
    }
  };

  const handleAddChapter = async () => {
    if (!novel) return;
    if (activeChapter) {
      maybeAutoArchiveChapter(activeChapter, 800);
    }
    try {
      const nextNum = chapters.length > 0 ? Math.max(...chapters.map((c) => c.number)) + 1 : 1;
      const road = (novel.roadmap || []).find((r) => r.chapterNumber === nextNum);
      const activeStyleLabel = params.customStyle.trim();
      const res = await api.createChapter(novel.id, {
        title: road?.title ? `第${nextNum}章　${road.title}` : `第${nextNum}章`,
        modelId: currentModelDisplay.id,
        modelLabel: currentModelDisplay.label,
        styleId: activeStyleLabel ? 'custom' : '',
        styleLabel: activeStyleLabel,
        targetWords: params.targetWords,
      });
      if (road?.goal) {
        res.chapter.prompt = road.goal;
        api.updateChapter(res.chapter.id, { prompt: road.goal }).catch(() => {});
      }
      setChapters((prev) => [...prev, res.chapter]);
      setActiveChapterId(res.chapter.id);
      setExpandedRoadmapNum(res.chapter.number);
      setMobileSidebarOpen(false);
      showToast(`已新建第 ${res.chapter.number} 章${road?.goal ? '（已自动带入路线图目标）' : ''}`);
    } catch (err: any) {
      showToast(err?.message || '新建章节失败');
    }
  };

  const handleDeleteChapter = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    if (chapters.length <= 1) {
      showToast('至少保留一个章节');
      return;
    }
    const target = chapters.find((c) => c.id === id);
    if (target && target.content.trim() && !window.confirm(`确定删除「${target.title}」吗？`)) {
      return;
    }
    try {
      await api.deleteChapter(id);
      const remaining = chapters
        .filter((c) => c.id !== id)
        .map((c, idx) => ({ ...c, number: idx + 1 }));
      setChapters(remaining);
      if (activeChapterId === id && remaining.length > 0) {
        setActiveChapterId(remaining[remaining.length - 1].id);
      }
    } catch (err: any) {
      showToast(err?.message || '删除失败');
    }
  };

  const buildSystemContent = (
    mode: 'write' | 'continue',
    snippets: RetrievedSnippet[],
    options: { omitLengthRule?: boolean; compiledMemoryText?: string } = {}
  ): string => {
    const isShort = novel?.workMode === 'short';
    const styleGuide = params.customStyle.trim() ? `目标文风：${params.customStyle.trim()}` : '';

    const sceneTarget = isShort
      ? params.targetWords
      : params.targetWords >= 4000
        ? Math.min(2500, Math.max(1800, params.targetWords - countProseChars(activeChapter?.content || '')))
        : params.targetWords;

    const lengthRule = options.omitLengthRule
      ? ''
      : isShort
        ? mode === 'continue'
          ? `字数与结构：这是一篇独立的完整短篇小说，总目标约 ${params.targetWords} 中文字符，请顺接前文自然推进并完成收束，不要分章节号。`
          : `字数与结构：这是一篇独立的完整短篇小说，目标约 ${params.targetWords} 中文字符，请一次性写出完整的起承转合、冲突推进与余韵收束，不要分章节号。`
        : params.targetWords >= 4000
          ? `字数节奏：本章总目标约 ${params.targetWords} 字，本次请专注写透当前场次（约 ${sceneTarget} 中文字符），保留后续场次的展开空间，不要强行草率收尾。`
          : `字数目标：本次输出约 ${sceneTarget} 中文字符，保持场景完整与自然收束。`;

    const systemParts = [
      isShort
        ? '你是 Edda，一位注重结构完整、人物鲜活与文学质感的中文短篇小说作家。'
        : '你是 Edda，一位注重长篇连贯性、人物性格一致性与文学细节的中文小说作家。',
      '写作准则：直接输出高质量小说正文，不要写开场白或结尾总结，不要用 Markdown 标题或列表符号，以自然段落呈现、段落之间用空行清晰分段；严禁复述提示词或照抄上文衔接内容，严格遵守全书主旨与每位角色的性格底线、说话口癖，绝不 OOC。',
      styleGuide,
      lengthRule,
    ].filter(Boolean);

    if (novel?.injectIntoPrompt) {
      if (!isShort && options.compiledMemoryText && options.compiledMemoryText.trim()) {
        const cleanTitle = novel.title.trim();
        const titleLine =
          cleanTitle && cleanTitle !== '未命名长篇' ? `【作品名】${cleanTitle}\n\n` : '';
        systemParts.push(
          `\n请严格遵循以下由上下文编译器按预算裁剪的四层长篇记忆锚点：\n${titleLine}${options.compiledMemoryText.trim()}`
        );
        return systemParts.join('\n');
      }
      const loreBlocks: string[] = [];
      const cleanTitle = novel.title.trim();
      if (cleanTitle && cleanTitle !== '未命名长篇' && cleanTitle !== '未命名短篇' && !/^短篇新稿\s*\d+$/.test(cleanTitle)) {
        loreBlocks.push(`【作品名】${cleanTitle}`);
      }

      if (isShort) {
        if (novel.theme?.trim()) {
          loreBlocks.push(`【故事主旨与创作底线】\n${novel.theme.trim()}`);
        }
        if (novel.worldSetting.trim()) {
          loreBlocks.push(`【世界观与时代背景】\n${novel.worldSetting.trim()}`);
        }
        const validCards = (novel.characterCards || []).filter((c) => c.name.trim());
        if (validCards.length > 0) {
          const cardLines = validCards.map((c) => {
            const segs = [
              `${c.name.trim()}`,
              c.coreTraits.trim() ? `性格底线：${c.coreTraits.trim()}` : '',
              c.speechStyle.trim() ? `说话习惯：${c.speechStyle.trim()}` : '',
              c.currentState.trim() ? `当前状态：${c.currentState.trim()}` : '',
              c.relationships.trim() ? `人物关系：${c.relationships.trim()}` : '',
            ].filter(Boolean);
            return `- ${segs.join('｜')}`;
          });
          loreBlocks.push(`【主要人物卡】\n${cardLines.join('\n')}`);
        }
        if (loreBlocks.length > 0) {
          systemParts.push(`\n请遵循以下短篇设定：\n${loreBlocks.join('\n\n')}`);
        }
      } else {
        // Layer 1: Immutable Theme Anchor & Finale Convergence
        const roadmapList = [...(novel.roadmap || [])].sort((a, b) => a.chapterNumber - b.chapterNumber);
        const curNum = activeChapter?.number || 1;
        const curRoad = roadmapList.find((r) => r.chapterNumber === curNum);
        const nextRoad = roadmapList.find((r) => r.chapterNumber === curNum + 1);
        const finalRoad = roadmapList.length > 1 ? roadmapList[roadmapList.length - 1] : null;

        if (novel.theme?.trim()) {
          const finaleHint =
            finalRoad && finalRoad.chapterNumber > curNum && finalRoad.goal.trim()
              ? `\n全书终局锚点（第${finalRoad.chapterNumber}章）：${finalRoad.goal.trim()}`
              : '';
          loreBlocks.push(`【全书主旨与不可违背底线】\n${novel.theme.trim()}${finaleHint}`);
        }
        if (novel.worldSetting.trim()) {
          loreBlocks.push(`【世界观与时代基调】\n${novel.worldSetting.trim()}`);
        }

        // Layer 1.5: Current Chapter Roadmap Goal, Forbidden Zone & Next-Chapter Handoff
        if (curRoad || nextRoad) {
          const roadLines: string[] = [];
          if (curRoad?.goal?.trim()) {
            roadLines.push(`本章（第${curNum}章）推进目标：${curRoad.goal.trim()}`);
          }
          if (curRoad?.forbidden?.trim()) {
            roadLines.push(`本章禁区（严禁提前揭露或违背）：${curRoad.forbidden.trim()}`);
          }
          if (nextRoad?.goal?.trim()) {
            roadLines.push(
              `下一章（第${curNum + 1}章）预告：${nextRoad.goal.trim()}（请为下一章留出接口，不要在本章提前把下一章的冲突演完）`
            );
          }
          if (roadLines.length > 0) {
            loreBlocks.push(`【本章路线目标与禁区】\n${roadLines.join('\n')}`);
          }
        }

        // Layer 2: Structured Character State Cards (only visible cards)
        const validCards = (novel.characterCards || []).filter((c) => c.name.trim());
        if (validCards.length > 0) {
          const cardLines = validCards.map((c) => {
            const segs = [
              `${c.name.trim()}`,
              c.coreTraits.trim() ? `性格底线：${c.coreTraits.trim()}` : '',
              c.speechStyle.trim() ? `说话习惯：${c.speechStyle.trim()}` : '',
              c.currentState.trim() ? `当前状态：${c.currentState.trim()}` : '',
              c.relationships.trim() ? `人物关系：${c.relationships.trim()}` : '',
            ].filter(Boolean);
            return `- ${segs.join('｜')}`;
          });
          loreBlocks.push(`【角色状态卡】\n${cardLines.join('\n')}`);
        }

        // Layer 2.5: Foreshadowing State Machine (due now / overdue / open pool / resolved do-not-repeat)
        const fsItems = (novel.foreshadowingItems || []).filter((f) => f.title.trim());
        if (fsItems.length > 0) {
          const fsLines: string[] = [];
          const dueNow = fsItems.filter(
            (f) => (f.status === 'open' || f.status === 'reinforced') && f.targetChapter === curNum
          );
          const overdue = fsItems.filter(
            (f) =>
              (f.status === 'open' || f.status === 'reinforced') &&
              f.targetChapter !== null &&
              f.targetChapter < curNum
          );
          const openPool = fsItems.filter(
            (f) =>
              (f.status === 'open' || f.status === 'reinforced') &&
              (f.targetChapter === null || f.targetChapter > curNum)
          );
          const resolved = fsItems.filter((f) => f.status === 'resolved');

          if (dueNow.length > 0) {
            fsLines.push(
              `本章必须推进/回收：\n${dueNow
                .map((f) => `- ${f.title}（第${f.plantedChapter}章埋设${f.detail ? `：${f.detail}` : ''}）`)
                .join('\n')}`
            );
          }
          if (overdue.length > 0) {
            fsLines.push(
              `超期未收提醒：\n${overdue
                .map((f) => `- ${f.title}（原定第${f.targetChapter}章回收${f.detail ? `：${f.detail}` : ''}）`)
                .join('\n')}`
            );
          }
          if (openPool.length > 0) {
            fsLines.push(
              `在手未收伏笔池：${openPool
                .slice(0, 8)
                .map((f) => `${f.title}(第${f.plantedChapter}章埋)`)
                .join('；')}`
            );
          }
          if (resolved.length > 0) {
            fsLines.push(
              `已回收伏笔（剧情已揭晓，严禁当作新秘密重复揭秘）：${resolved
                .slice(-8)
                .map((f) => `${f.title}(第${f.resolvedChapter || '?'}章已收)`)
                .join('；')}`
            );
          }
          if (fsLines.length > 0) {
            loreBlocks.push(`【伏笔状态机】\n${fsLines.join('\n')}`);
          }
        }

        // Layer 3: Per-chapter Chronological Event Ledger (archived chapters only)
        if (earlierChaptersWithLedger.length > 0) {
          const ledgerLines = earlierChaptersWithLedger.map((c) => {
            const sum = c.summary?.trim() ? c.summary.trim() : '';
            const fore = c.foreshadowing?.trim() ? `（线索：${c.foreshadowing.trim()}）` : '';
            return `[第${c.number}章 ${c.title}] ${sum}${fore}`;
          });
          loreBlocks.push(`【前序事件账本】\n${ledgerLines.join('\n')}`);
        }

        // Layer 4: Cross-chapter retrieved historical prose snippets
        if (snippets.length > 0) {
          const snipLines = snippets.map(
            (s) => `[摘自第${s.chapterNumber}章·${s.chapterTitle}]\n${s.text}`
          );
          loreBlocks.push(`【跨章历史原文召回（核对细节与口癖）】\n${snipLines.join('\n\n')}`);
        }

        if (loreBlocks.length > 0) {
          systemParts.push(`\n请严格遵循以下四层长篇记忆锚点：\n${loreBlocks.join('\n\n')}`);
        }
      }
    }

    return systemParts.join('\n');
  };

  const buildMessages = (
    userPrompt: string,
    mode: 'write' | 'continue',
    snippets: RetrievedSnippet[],
    compiledMemoryText = ''
  ): Array<{ role: 'system' | 'user' | 'assistant'; content: string }> => {
    const isShort = novel?.workMode === 'short';
    const systemContent = buildSystemContent(mode, snippets, { compiledMemoryText });

    if (mode === 'continue' && activeChapter?.content.trim()) {
      const remembered = lastWritePromptRef.current[activeChapter.id] || '';
      const isSameAsOriginalPrompt = Boolean(remembered && remembered === userPrompt.trim());
      return buildManualContinueMessages({
        systemContent,
        userPrompt,
        existingContent: activeChapter.content,
        isShort: Boolean(isShort),
        title: novel?.title,
        chapterTitle: activeChapter.title,
        prevChapterEnding: params.includePrevEnding ? prevChapter?.content : '',
        isSameAsOriginalPrompt,
        targetWords: params.targetWords,
      });
    }

    const messages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }> = [
      { role: 'system', content: systemContent },
    ];

    if (activeChapter) {
      if (isShort) {
        const titleHead =
          novel?.title.trim() && !/^短篇新稿\s*\d+$/.test(novel.title.trim()) && novel.title.trim() !== '未命名短篇'
            ? `短篇标题：${novel.title.trim()}\n\n`
            : '';
        messages.push({
          role: 'user',
          content: `${titleHead}【故事梗概与写作要求】\n${userPrompt.trim()}`,
        });
      } else {
        const prevTail =
          params.includePrevEnding && prevChapter?.content.trim()
            ? `\n\n【上一章末尾衔接片段】\n${prevChapter.content.trim().slice(-2000)}`
            : '';
        messages.push({
          role: 'user',
          content: `章节标题：${activeChapter.title}${prevTail}\n\n【本场剧情细纲与指令】\n${userPrompt.trim()}`,
        });
      }
    }

    return messages;
  };

  const handleGenerate = async (mode: 'write' | 'continue' = 'write') => {
    if (isStreaming || !activeChapter || !novel) return;
    const isShort = novel.workMode === 'short';

    const promptText = activeChapter.prompt.trim();
    if (mode === 'write' && !promptText) {
      setErrorMsg(isShort ? '请先输入短篇故事梗概或写作要求。' : '请先输入本章剧情细纲或场次指令。');
      promptRef.current?.focus();
      return;
    }

    setErrorMsg(null);
    setIsStreaming(true);
    setBeatProgress(null);
    setLiveTokens(0);

    if (mode === 'write' && promptText) {
      lastWritePromptRef.current[activeChapter.id] = promptText;
    }

    // Compile scene-scoped, budget-enforced 50K-word 4-layer memory context (L0 Canon/Physics + L1 Arc/Roadmap + L2 Cast/Epistemic/Foreshadow + L3 Ledger/Hybrid-RAG)
    let retrieved: RetrievedSnippet[] = [];
    let compiledMemoryText = '';
    if (!isShort && novel.injectIntoPrompt) {
      try {
        const compiled = await api.compileContext(novel.id, {
          currentChapterNumber: activeChapter.number,
          scenePrompt: promptText,
          currentChapterContent: activeChapter.content.slice(-500),
          budgetChars: params.memoryBudgetChars,
          enableRetrieval: params.enableMemoryRetrieval && activeChapter.number > 1,
          maxSnippets: 3,
        });
        compiledMemoryText = compiled.compiledMemoryText || '';
        retrieved = compiled.retrievedSnippets || [];
        setCompiledContext(compiled);
        setLastRetrieved(retrieved);
      } catch (err: any) {
        setCompiledContext(null);
        setLastRetrieved([]);
        showToast(`四层记忆编译失败，本次将退回基础设定生成：${err?.message || '请检查后端服务状态'}`);
      }
    } else {
      setCompiledContext(null);
      setLastRetrieved([]);
    }

    const baseContent =
      mode === 'continue' && activeChapter.content.trim()
        ? `${activeChapter.content.trimEnd()}\n\n`
        : '';
    const prevContent = activeChapter.content;
    const prevThinking = activeChapter.thinking;

    let nextSnapshots = activeChapter.snapshots || [];
    if (mode === 'write' && prevContent.trim()) {
      const snap: DraftSnapshot = {
        id: `snap-${Date.now()}`,
        createdAt: activeChapter.updatedAt || Date.now(),
        modelId: activeChapter.modelId,
        modelLabel: activeChapter.modelLabel,
        styleLabel: activeChapter.styleLabel,
        prompt: activeChapter.prompt,
        content: prevContent,
        thinking: prevThinking,
        thinkingEnabled: activeChapter.thinkingEnabled,
        charCount: countProseChars(prevContent),
        tokensPerSec: activeChapter.tokensPerSec,
        durationSec: activeChapter.durationSec,
      };
      nextSnapshots = [snap, ...nextSnapshots].slice(0, 8);
    }

    const activeStyleLabel = params.customStyle.trim();

    const chapterId = activeChapter.id;
    const runMetaPatch: Partial<Chapter> = {
      modelId: currentModelDisplay.id,
      modelLabel: currentModelDisplay.label,
      styleId: activeStyleLabel ? 'custom' : '',
      styleLabel: activeStyleLabel,
      targetWords: params.targetWords,
      thinkingEnabled: params.enableThinking,
      tokensPerSec: null,
      durationSec: null,
      snapshots: nextSnapshots,
    };

    // Live mutable accumulators avoid stale React closures on Stop/Abort or across multi-beat steps
    let latestContent = baseContent;
    let latestThinking = '';
    const baseChapterSnapshot: Chapter = {
      ...activeChapter,
      ...runMetaPatch,
      content: baseContent,
      thinking: '',
    };

    const syncLiveChapter = (content: string, thinking: string) => {
      latestContent = content;
      latestThinking = thinking;
      setChapters((prev) =>
        prev.map((ch) =>
          ch.id === chapterId
            ? { ...ch, ...runMetaPatch, content, thinking, updatedAt: Date.now() }
            : ch
        )
      );
      if (isActiveRef.current && readerScrollRef.current) {
        const el = readerScrollRef.current;
        if (el.scrollHeight - el.scrollTop - el.clientHeight < 140) {
          el.scrollTop = el.scrollHeight;
        }
      }
    };

    updateActiveChapter({
      content: baseContent,
      thinking: '',
      ...runMetaPatch,
    });

    const controller = new AbortController();
    abortRef.current = controller;

    const plannedBeats =
      mode === 'write' && params.autoExpand ? recommendBeatCount(params.targetWords) : 1;
    const effLoraScale = currentModelDisplay.kind === 'lora' ? params.loraScale : 1.0;
    const useTwoStageRewrite = Boolean(
      params.twoStageStyleRewrite && currentModelDisplay.kind !== 'base' && editorBrain?.ready
    );

    try {
      let finalContent = baseContent;
      let finalThinking = '';
      let finalTokensPerSec: number | null = null;
      let finalDurationSec: number | null = null;
      let wasTruncatedByLength = false;
      let lastFinishReason = 'stop';

      if (useTwoStageRewrite) {
        // ───────── Scheme A Two-Stage Pipeline: Editor Brain Logic Draft -> Local LoRA Style Rewrite ─────────
        setBeatProgress({
          stage: 'planning',
          index: 0,
          total: 2,
          title: `阶段 1/2 · ${editorBrain?.model || '编辑脑'} 撰写严密逻辑初稿`,
        });

        const shortMemoryFallback =
          isShort && novel.injectIntoPrompt
            ? [
                novel.theme?.trim() ? `主旨：${novel.theme.trim()}` : '',
                novel.worldSetting?.trim() ? `世界观：${novel.worldSetting.trim()}` : '',
                (novel.characterCards || []).filter((c) => c.name.trim()).length > 0
                  ? `主要角色：\n${(novel.characterCards || [])
                      .filter((c) => c.name.trim())
                      .map((c) => `- ${c.name}｜底线:${c.coreTraits}｜口癖:${c.speechStyle}｜现状:${c.currentState}`)
                      .join('\n')}`
                  : '',
              ]
                .filter(Boolean)
                .join('\n\n')
            : '';

        const stage1TargetWords = Math.min(3600, Math.max(800, params.targetWords));
        const logicMsgs = buildLogicDraftMessages({
          compiledMemoryText: compiledMemoryText || shortMemoryFallback,
          userPrompt: promptText,
          targetWords: stage1TargetWords,
          isShort,
          mode,
          title: novel.title,
          chapterTitle: activeChapter.title,
          prevEnding: params.includePrevEnding ? prevChapter?.content : '',
          existingContent: mode === 'continue' ? prevContent : '',
        });

        const draftRes = await api.editorComplete(
          {
            messages: logicMsgs,
            temperature: 0.45,
            maxTokens: Math.min(4096, Math.round(stage1TargetWords * 1.55) + 400),
            prefer: 'editor_api',
          },
          controller.signal
        );
        const logicDraft = String(draftRes.content || '').trim();
        if (!logicDraft) {
          throw new Error('阶段 1 编辑脑未返回有效剧情逻辑初稿');
        }

        const draftThinkingBanner = `[方案 A · 阶段 1 编辑脑（${draftRes.model}）剧情逻辑初稿]\n\n${logicDraft}`;
        syncLiveChapter(baseContent, draftThinkingBanner);

        const rewriteChunks = splitDraftForStyleRewrite(logicDraft, 500);
        const inferredPov = inferNarrativePovFromText(`${promptText}\n${logicDraft}`);
        const customStyleNote = params.customStyle.trim();

        let accumulatedStyled = baseContent.trimEnd();
        let totalGenTokens = 0;
        let totalDuration = 0;

        for (let cIdx = 0; cIdx < rewriteChunks.length; cIdx++) {
          if (controller.signal.aborted) {
            throw new DOMException('Aborted', 'AbortError');
          }
          const plainChunk = rewriteChunks[cIdx];
          setBeatProgress({
            stage: 'writing',
            index: cIdx + 1,
            total: rewriteChunks.length,
            title: `阶段 2/2 · ${currentModelDisplay.label} 同构文风重写`,
          });

          const prevStyledTail = accumulatedStyled ? accumulatedStyled.slice(-160) : '';
          const rewriteMsgs = buildStyleRewriteMessages({
            plainDraft: plainChunk,
            prevStyledTail,
            narrativePov: inferredPov,
            styleNote: customStyleNote,
          });

          const chunkMaxTokens = Math.min(3200, Math.round(plainChunk.length * 2.8) + 350);
          const prefixBeforeChunk = accumulatedStyled;
          const tokensBefore = totalGenTokens;

          const chunkRes = await streamNovelCompletion({
            model: currentModelDisplay.id,
            messages: rewriteMsgs,
            temperature: params.temperature,
            topP: params.topP,
            topK: params.topK,
            minP: params.minP,
            repetitionPenalty: params.repetitionPenalty,
            presencePenalty: params.presencePenalty,
            dryMultiplier: params.dryMultiplier,
            loraScale: effLoraScale,
            maxTokens: chunkMaxTokens,
            enableThinking: false,
            signal: controller.signal,
            onDelta: ({ content, tokenCount }) => {
              setLiveTokens(tokensBefore + tokenCount);
              const cleanedSeg = prefixBeforeChunk ? stripSeamOverlap(prefixBeforeChunk, content) : content;
              const combined =
                prefixBeforeChunk && cleanedSeg
                  ? `${prefixBeforeChunk}\n\n${cleanedSeg}`
                  : prefixBeforeChunk || cleanedSeg;
              syncLiveChapter(combined, draftThinkingBanner);
            },
          });

          const finalSeg = prefixBeforeChunk
            ? stripSeamOverlap(prefixBeforeChunk, chunkRes.content).trim()
            : chunkRes.content.trim();
          if (chunkRes.finishReason === 'length' || chunkRes.finishReason === 'incomplete') {
            wasTruncatedByLength = true;
            lastFinishReason = chunkRes.finishReason;
          }
          accumulatedStyled =
            prefixBeforeChunk && finalSeg
              ? `${prefixBeforeChunk}\n\n${finalSeg}`
              : prefixBeforeChunk || finalSeg;
          totalGenTokens += chunkRes.tokenCount;
          totalDuration += chunkRes.durationSec;

          syncLiveChapter(accumulatedStyled, draftThinkingBanner);
          scheduleChapterSave(
            {
              ...baseChapterSnapshot,
              content: accumulatedStyled,
              thinking: draftThinkingBanner,
              updatedAt: Date.now(),
            },
            true
          );
        }

        finalContent = accumulatedStyled;
        finalThinking = draftThinkingBanner;
        finalDurationSec = Number(totalDuration.toFixed(1));
        finalTokensPerSec = totalDuration > 0.1 ? Number((totalGenTokens / totalDuration).toFixed(1)) : null;
      } else if (plannedBeats > 1) {
        setBeatProgress({
          stage: 'planning',
          index: 0,
          total: plannedBeats,
          title: '拆分连贯场次',
        });

        const validCards = novel.injectIntoPrompt
          ? (novel.characterCards || []).filter((c) => c.name.trim())
          : [];
        const charactersSummary = validCards
          .map((c) => `- ${c.name.trim()}${c.coreTraits.trim() ? `：${c.coreTraits.trim()}` : ''}`)
          .join('\n');

        let rawPlan = '';
        try {
          const planRes = await api.editorComplete(
            {
              messages: buildBeatPlannerMessages({
                promptText,
                beatCount: plannedBeats,
                targetWords: params.targetWords,
                isShort,
                title: isShort ? novel.title : activeChapter.title,
                theme: novel.injectIntoPrompt ? novel.theme : '',
                worldSetting: novel.injectIntoPrompt ? novel.worldSetting : '',
                charactersSummary,
              }),
              temperature: 0.2,
              maxTokens: 1600,
              prefer: 'editor_api',
            },
            controller.signal
          );
          rawPlan = planRes.content || '';
        } catch (planErr: any) {
          if (planErr?.name === 'AbortError') throw planErr;
          rawPlan = '';
        }

        const plan = parseScenePlan(rawPlan, promptText, plannedBeats, params.targetWords);
        const baseSystem = buildSystemContent('write', retrieved, {
          omitLengthRule: true,
          compiledMemoryText,
        });
        let accumulatedProse = '';
        const thinkingBlocks: string[] = [];
        let totalGenTokens = 0;
        let totalDuration = 0;

        for (let bIdx = 0; bIdx < plan.beats.length; bIdx++) {
          if (controller.signal.aborted) {
            throw new DOMException('Aborted', 'AbortError');
          }
          const beat = plan.beats[bIdx];
          setBeatProgress({
            stage: 'writing',
            index: bIdx + 1,
            total: plan.beats.length,
            title: beat.title,
            usedFallback: plan.usedFallback,
          });

          const beatMessages = buildSceneBeatMessages({
            baseSystemContent: baseSystem,
            overallPrompt: promptText,
            plan,
            beatIndex: bIdx,
            accumulatedProse,
            isShort,
            title: novel.title,
            chapterTitle: activeChapter.title,
            prevChapterEnding: params.includePrevEnding ? prevChapter?.content : '',
            targetWords: params.targetWords,
          });

          const beatMaxTokens = Math.min(
            4096,
            Math.round(beat.targetChars * 1.65) + (params.enableThinking ? 1400 : 400)
          );
          const prefixBeforeBeat = accumulatedProse;
          const prevThinkingText = thinkingBlocks.join('\n\n');
          const tokensBeforeBeat = totalGenTokens;

          const beatRes = await streamNovelCompletion({
            model: currentModelDisplay.id,
            messages: beatMessages,
            temperature: params.temperature,
            topP: params.topP,
            topK: params.topK,
            minP: params.minP,
            repetitionPenalty: params.repetitionPenalty,
            presencePenalty: params.presencePenalty,
            dryMultiplier: params.dryMultiplier,
            loraScale: effLoraScale,
            maxTokens: beatMaxTokens,
            enableThinking: params.enableThinking,
            signal: controller.signal,
            onDelta: ({ content, thinking, tokenCount }) => {
              setLiveTokens(tokensBeforeBeat + tokenCount);
              const cleanedSeg = prefixBeforeBeat
                ? stripSeamOverlap(prefixBeforeBeat, content)
                : content;
              const combinedContent =
                prefixBeforeBeat && cleanedSeg
                  ? `${prefixBeforeBeat}\n\n${cleanedSeg}`
                  : prefixBeforeBeat || cleanedSeg;
              const currentThinkSeg = thinking.trim()
                ? `[第 ${bIdx + 1} 幕 · ${beat.title}]\n${thinking.trim()}`
                : '';
              const combinedThinking = [prevThinkingText, currentThinkSeg]
                .filter(Boolean)
                .join('\n\n');
              syncLiveChapter(combinedContent, combinedThinking);
            },
          });

          const finalSeg = prefixBeforeBeat
            ? stripSeamOverlap(prefixBeforeBeat, beatRes.content).trim()
            : beatRes.content.trim();
          if (beatRes.finishReason === 'length' || beatRes.finishReason === 'incomplete') {
            wasTruncatedByLength = true;
            lastFinishReason = beatRes.finishReason;
          }
          accumulatedProse =
            prefixBeforeBeat && finalSeg
              ? `${prefixBeforeBeat}\n\n${finalSeg}`
              : prefixBeforeBeat || finalSeg;
          if (beatRes.thinking.trim()) {
            thinkingBlocks.push(`[第 ${bIdx + 1} 幕 · ${beat.title}]\n${beatRes.thinking.trim()}`);
          }
          totalGenTokens += beatRes.tokenCount;
          totalDuration += beatRes.durationSec;

          const midThinking = thinkingBlocks.join('\n\n');
          syncLiveChapter(accumulatedProse, midThinking);
          scheduleChapterSave(
            {
              ...baseChapterSnapshot,
              content: accumulatedProse,
              thinking: midThinking,
              updatedAt: Date.now(),
            },
            true
          );
        }

        finalContent = accumulatedProse;
        finalThinking = thinkingBlocks.join('\n\n');
        finalDurationSec = Number(totalDuration.toFixed(1));
        finalTokensPerSec =
          totalDuration > 0.1 ? Number((totalGenTokens / totalDuration).toFixed(1)) : null;
      } else {
        const effectiveSceneWords = isShort
          ? params.targetWords
          : params.targetWords >= 4000
            ? 2500
            : params.targetWords;
        const estimatedMaxTokens = Math.min(
          8192,
          Math.round(effectiveSceneWords * 1.45) + (params.enableThinking ? 1400 : 400)
        );

        const result = await streamNovelCompletion({
          model: currentModelDisplay.id,
          messages: buildMessages(promptText, mode, retrieved, compiledMemoryText),
          temperature: params.temperature,
          topP: params.topP,
          topK: params.topK,
          minP: params.minP,
          repetitionPenalty: params.repetitionPenalty,
          presencePenalty: params.presencePenalty,
          dryMultiplier: params.dryMultiplier,
          loraScale: effLoraScale,
          maxTokens: estimatedMaxTokens,
          enableThinking: params.enableThinking,
          signal: controller.signal,
          onDelta: ({ content, thinking, tokenCount }) => {
            setLiveTokens(tokenCount);
            const seg =
              mode === 'continue' && prevContent.trim()
                ? stripSeamOverlap(prevContent, content)
                : content;
            const combined = baseContent && seg ? `${baseContent}${seg}` : baseContent || seg;
            syncLiveChapter(combined, thinking);
          },
        });

        const finalSeg =
          mode === 'continue' && prevContent.trim()
            ? stripSeamOverlap(prevContent, result.content)
            : result.content;
        if (result.finishReason === 'length' || result.finishReason === 'incomplete') {
          wasTruncatedByLength = true;
          lastFinishReason = result.finishReason;
        }
        finalContent = baseContent && finalSeg ? `${baseContent}${finalSeg}` : baseContent || finalSeg;
        finalThinking = result.thinking;
        finalTokensPerSec = result.tokensPerSec;
        finalDurationSec = result.durationSec;
      }

      const finalPatch: Partial<Chapter> = {
        ...runMetaPatch,
        content: finalContent,
        thinking: finalThinking,
        tokensPerSec: finalTokensPerSec,
        durationSec: finalDurationSec,
      };
      const finishedCh: Chapter = {
        ...baseChapterSnapshot,
        ...finalPatch,
        updatedAt: Date.now(),
      };
      setChapters((prev) => prev.map((ch) => (ch.id === chapterId ? finishedCh : ch)));
      setNovels((prev) =>
        prev.map((n) => {
          if (n.id !== novel.id) return n;
          const totalChars = chapters.reduce(
            (sum, c) => sum + countProseChars(c.id === chapterId ? finishedCh.content : c.content),
            0
          );
          return {
            ...n,
            totalChars,
            modelId: finishedCh.modelId,
            modelLabel: finishedCh.modelLabel,
            baseModel: selectedAdapter?.baseModel || '',
            updatedAt: finishedCh.updatedAt,
          };
        })
      );
      scheduleChapterSave(finishedCh, true);
      onRefreshModels();
      if (wasTruncatedByLength) {
        showToast(
          lastFinishReason === 'incomplete'
            ? '生成流中途断开，文末可能未写完；已保留已出正文并跳过自动记忆归档，可点「继续」顺接'
            : '本次生成触及长度上限，文末可能未写完；已跳过自动记忆归档，可点「继续」顺接'
        );
      } else if (!isActiveRef.current) {
        showToast(`写作后台生成已完成（${countProseChars(finishedCh.content)} 字），切回「写作」即可查看`);
      }

      // Post-generation hooks: skip auto-archive when truncated so incomplete drafts never pollute memory
      const newLen = countProseChars(finishedCh.content);
      const prevArchivedLen = Number(finishedCh.archivedContentLen || 0);
      if (!wasTruncatedByLength && !isShort && novel?.autoArchive && newLen - prevArchivedLen >= 1200) {
        void extractChapterMemory(finishedCh, { silent: true });
      }
      if (novel?.autoCritic && newLen >= 300) {
        void runConsistencyCritic(finishedCh, { silent: true });
      }
    } catch (err: any) {
      if (err?.name === 'AbortError') {
        const savedOnAbort: Chapter = {
          ...baseChapterSnapshot,
          content: latestContent,
          thinking: latestThinking,
          updatedAt: Date.now(),
        };
        setChapters((prev) => prev.map((ch) => (ch.id === chapterId ? savedOnAbort : ch)));
        if (countProseChars(latestContent) > 0) {
          setNovels((prev) =>
            prev.map((n) =>
              n.id === novel.id
                ? {
                    ...n,
                    modelId: savedOnAbort.modelId,
                    modelLabel: savedOnAbort.modelLabel,
                    baseModel: selectedAdapter?.baseModel || '',
                    updatedAt: savedOnAbort.updatedAt,
                  }
                : n
            )
          );
        }
        scheduleChapterSave(savedOnAbort, true);
        showToast(
          countProseChars(latestContent) > 0
            ? `已停止生成，已保存 ${countProseChars(latestContent)} 字`
            : '已停止生成'
        );
      } else if (err?.code === 'MODEL_SWITCH_REQUIRED') {
        setErrorMsg(err.message);
        requestModelHotSwitch({
          adapterKey: selectedAdapter?.adapterKey,
          baseModel: selectedAdapter ? undefined : currentModelDisplay.baseModel,
          label: currentModelDisplay.label,
        });
      } else {
        setErrorMsg(err?.message || '生成失败，请检查 GPU 节点是否在线。');
      }
    } finally {
      abortRef.current = null;
      setBeatProgress(null);
      setIsStreaming(false);
    }
  };

  // Extract 4-layer memory diff (summary + character dynamic states + foreshadowing + epistemic facts + timeline)
  // Manual runs open a Diff Review panel first so writers verify changes before committing (prevents 50k-word drift).
  const applyMemoryDiffNow = async (
    chapterId: string,
    diff: MemoryDiffProposal,
    silent = false,
    expectedContentVersion?: number
  ) => {
    if (!novel) return;
    if (!silent) setApplyingMemoryDiff(true);
    try {
      const res = await api.applyMemoryDiff(novel.id, {
        chapterId,
        diff,
        ...(expectedContentVersion !== undefined ? { expectedContentVersion } : {}),
      });
      setChapters((prev) => prev.map((item) => (item.id === res.chapter.id ? res.chapter : item)));
      setNovel((prev) =>
        prev
          ? {
              ...prev,
              characterCards: res.characterCards,
              foreshadowingItems: res.foreshadowingItems,
              roadmap: res.roadmap,
              canonRules: res.memoryBundle.canonRules,
              arcs: res.memoryBundle.arcs,
              epistemicFacts: res.memoryBundle.epistemicFacts,
              timelineEvents: res.memoryBundle.timelineEvents,
              chunkStats: res.memoryBundle.chunkStats,
              updatedAt: Date.now(),
            }
          : prev
      );
      setPendingMemoryDiff(null);
      if (silent) {
        showToast(`已自动归档第 ${res.chapter.number} 章账本、角色动态、信息差与时间线`);
      } else {
        setMemoryTab('ledger');
        showToast(`已确认写入第 ${res.chapter.number} 章四层记忆，并同步更新 L3 检索索引`);
      }
    } catch (err: any) {
      if (err?.code === 'CONTENT_VERSION_CONFLICT' || err?.status === 409) {
        setPendingMemoryDiff(null);
        showToast('章节正文在抽取后已有新修改，旧版记忆增量已跳过，请重新抽取后再入库');
      } else if (!silent) {
        showToast(`写入记忆失败：${err?.message || '请稍后重试'}`);
      }
    } finally {
      if (!silent) setApplyingMemoryDiff(false);
    }
  };

  const extractChapterMemory = async (targetChapter: Chapter | null, opts: { silent?: boolean } = {}) => {
    const ch = targetChapter || activeChapter;
    if (!ch?.content.trim() || !novel) return;
    if (archivingChapterIdsRef.current.has(ch.id)) return;
    archivingChapterIdsRef.current.add(ch.id);
    if (!opts.silent) setIsSummarizing(true);

    try {
      if (pendingChapterRef.current?.id === ch.id) {
        await flushPendingSaves();
      }
      const res = await api.extractMemoryDiff(novel.id, {
        chapterId: ch.id,
        content: ch.content,
      });

      if (opts.silent) {
        await applyMemoryDiffNow(ch.id, res.diff, true, res.contentVersion);
      } else {
        setPendingMemoryDiff({
          chapterId: res.chapterId,
          chapterNumber: res.chapterNumber,
          contentVersion: res.contentVersion,
          provider: res.provider,
          model: res.model,
          diff: res.diff,
        });
        showToast('已抽取本章四层记忆增量，请在正文下方预览确认后写入');
      }
    } catch (err: any) {
      if (!opts.silent) {
        showToast(`归档抽取失败：${err?.message || '模型返回格式异常'}`);
      }
    } finally {
      archivingChapterIdsRef.current.delete(ch.id);
      if (!opts.silent) setIsSummarizing(false);
    }
  };

  const handleExtractChapterMemory = () => {
    if (isStreaming || isSummarizing) return;
    void extractChapterMemory(activeChapter, { silent: false });
  };

  // Post-Write 5-Category Consistency Critic
  const runConsistencyCritic = async (targetChapter?: Chapter | null, opts: { silent?: boolean } = {}) => {
    const ch = targetChapter || activeChapter;
    if (!ch?.content.trim() || !novel || isCritiquing) return;
    setIsCritiquing(true);
    try {
      const curNum = ch.number;
      const curRoad = (novel.roadmap || []).find((r) => r.chapterNumber === curNum);
      const validCards = (novel.characterCards || []).filter((c) => c.name.trim());
      const fsItems = (novel.foreshadowingItems || []).filter((f) => f.title.trim());
      const dueFs = fsItems.filter(
        (f) => (f.status === 'open' || f.status === 'reinforced') && f.targetChapter !== null && f.targetChapter <= curNum
      );
      const resolvedFs = fsItems.filter((f) => f.status === 'resolved');
      const priorLedger = chapters
        .filter((c) => c.number < curNum && c.summary?.trim())
        .map((c) => `[第${c.number}章] ${c.summary.trim()}`)
        .join('\n');

      const anchorText = [
        novel.theme?.trim() ? `【全书主旨与底线】${novel.theme.trim()}` : '',
        novel.worldSetting?.trim() ? `【世界观】${novel.worldSetting.trim()}` : '',
        curRoad?.goal?.trim() ? `【第${curNum}章目标】${curRoad.goal.trim()}` : '',
        curRoad?.forbidden?.trim() ? `【第${curNum}章禁区（严禁违背或剧透）】${curRoad.forbidden.trim()}` : '',
        validCards.length > 0
          ? `【角色状态卡】\n${validCards
              .map((c) => `- ${c.name}｜底线:${c.coreTraits}｜口癖:${c.speechStyle}｜现状:${c.currentState}｜关系:${c.relationships}`)
              .join('\n')}`
          : '',
        dueFs.length > 0 ? `【本章待收伏笔】${dueFs.map((f) => `${f.title}(${f.detail})`).join('；')}` : '',
        resolvedFs.length > 0 ? `【已回收伏笔（勿重复揭秘）】${resolvedFs.map((f) => f.title).join('；')}` : '',
        priorLedger ? `【前序事件账本】\n${priorLedger}` : '',
      ]
        .filter(Boolean)
        .join('\n\n');

      const proseSlice = ch.content.trim().slice(-5000);
      const res = await api.editorComplete({
        messages: [
          {
            role: 'system',
            content:
              '你是严格的长篇小说防穿帮审校编辑。只检查 5 类客观硬伤，不点评文采：\n' +
              '1. theme_forbidden: 违背全书底线或踩了本章禁区（提前剧透）\n' +
              '2. ooc: 角色言行明显违背角色卡性格底线或说话口癖\n' +
              '3. fact_state: 物品、伤势、地点、人物关系或信息差与前序账本冲突\n' +
              '4. foreshadowing: 漏掉本章指定必收伏笔，或把已回收伏笔当新秘密重演\n' +
              '5. timeline_repeat: 时间线错乱或与前文大段重复复读\n' +
              '严格输出合法 JSON（不要 Markdown 解释）：\n' +
              '{"ok": true或false, "summary": "一句话总评", "issues": [{"category": "上述5个枚举之一", "severity": "high或medium", "quote": "正文中出问题的原句摘录(15-60字)", "conflictSource": "冲突依据(如第2章账本/某角色卡/本章禁区)", "reason": "简明指出矛盾点", "suggestion": "具体修改方向"}]}\n' +
              '若无明显硬伤，返回 {"ok": true, "summary": "未发现主旨违背、人设 OOC、设定冲突或伏笔穿帮。", "issues": []}，切勿吹毛求疵编造问题。',
          },
          {
            role: 'user',
            content: `${anchorText || '（暂无额外设定锚点，请重点检查段落内部前后一致性与重复复读）'}\n\n【待审校正文（第${curNum}章）】\n${proseSlice}`,
          },
        ],
        temperature: 0.1,
        maxTokens: 1100,
      });

      const parsed = JSON.parse(stripJsonFence(res.content));
      const rawIssues: any[] = Array.isArray(parsed?.issues) ? parsed.issues : [];
      const issues: ConsistencyIssue[] = rawIssues.slice(0, 8).map((it, idx) => ({
        id: `iss_${Date.now().toString(36)}_${idx}`,
        category: (
          ['theme_forbidden', 'ooc', 'fact_state', 'foreshadowing', 'timeline_repeat'].includes(it?.category)
            ? it.category
            : 'fact_state'
        ) as ConsistencyIssue['category'],
        severity: it?.severity === 'high' ? 'high' : 'medium',
        quote: String(it?.quote || '').trim(),
        conflictSource: String(it?.conflictSource || '设定锚点').trim(),
        reason: String(it?.reason || '').trim(),
        suggestion: String(it?.suggestion || '').trim(),
      }));

      setCriticResult({
        chapterId: ch.id,
        ok: issues.length === 0,
        summary:
          String(parsed?.summary || '').trim() ||
          (issues.length === 0 ? '未发现明显主旨、人设或设定穿帮。' : `发现 ${issues.length} 处潜在穿帮点`),
        issues,
        checkedAt: Date.now(),
      });
      if (!opts.silent) {
        showToast(
          issues.length === 0
            ? '防穿帮审校通过：未发现设定冲突'
            : `防穿帮审校完成：发现 ${issues.length} 处潜在穿帮，请查看正文下方卡片`
        );
      }
    } catch (err: any) {
      if (!opts.silent) {
        showToast(`防穿帮审校失败：${err?.message || '请检查推理节点状态'}`);
      }
    } finally {
      setIsCritiquing(false);
    }
  };

  // Targeted single-paragraph patch for a detected consistency issue (auto-saves snapshot for undo)
  const handleFixConsistencyIssue = async (issue: ConsistencyIssue) => {
    if (!activeChapter?.content.trim() || !novel || isStreaming || fixingIssueId) return;
    setFixingIssueId(issue.id);
    try {
      const paras = activeChapter.content.split(/\n+/).map((p) => p.trim()).filter(Boolean);
      const quoteCore = issue.quote.replace(/[“”"'《》…]/g, '').trim();
      let targetIdx = paras.findIndex((p) => quoteCore && p.includes(quoteCore.slice(0, Math.min(18, quoteCore.length))));
      if (targetIdx === -1 && quoteCore.length >= 8) {
        targetIdx = paras.findIndex((p) => p.includes(quoteCore.slice(0, 8)));
      }
      if (targetIdx === -1) targetIdx = paras.length - 1;

      const beforePara = targetIdx > 0 ? paras[targetIdx - 1] : '';
      const targetPara = paras[targetIdx];
      const afterPara = targetIdx < paras.length - 1 ? paras[targetIdx + 1] : '';

      const res = await streamNovelCompletion({
        model: currentModelDisplay.id,
        messages: [
          {
            role: 'system',
            content:
              '你是长篇小说文字修订编辑。请只重写给定的「待修段落」以消除穿帮矛盾，严格保持原有文风、视角与前后文衔接，只输出修改后的这一段正文（不要解释、不要引号包裹）。',
          },
          {
            role: 'user',
            content:
              `【冲突依据】${issue.conflictSource}\n` +
              `【穿帮问题】${issue.reason}\n` +
              `【修订方向】${issue.suggestion}\n\n` +
              (beforePara ? `【上一段（勿改）】\n${beforePara}\n\n` : '') +
              `【待修段落】\n${targetPara}\n\n` +
              (afterPara ? `【下一段（勿改）】\n${afterPara}\n\n` : '') +
              '请直接输出修订后的该段正文：',
          },
        ],
        temperature: 0.45,
        topP: params.topP,
        topK: params.topK,
        minP: params.minP,
        repetitionPenalty: params.repetitionPenalty,
        presencePenalty: params.presencePenalty,
        dryMultiplier: params.dryMultiplier,
        loraScale: currentModelDisplay.kind === 'lora' ? params.loraScale : 1.0,
        maxTokens: Math.max(400, Math.round(targetPara.length * 1.8)),
        enableThinking: false,
        signal: new AbortController().signal,
        onDelta: () => {},
      });

      const rewritten = res.content.trim();
      if (!rewritten) throw new Error('模型未返回有效修订文本');

      const snap: DraftSnapshot = {
        id: `snap_${Date.now().toString(36)}`,
        createdAt: Date.now(),
        modelId: activeChapter.modelId,
        modelLabel: `${activeChapter.modelLabel}（修订前备份）`,
        styleLabel: activeChapter.styleLabel,
        prompt: activeChapter.prompt,
        content: activeChapter.content,
        thinking: activeChapter.thinking,
        thinkingEnabled: activeChapter.thinkingEnabled,
        charCount: countProseChars(activeChapter.content),
        tokensPerSec: activeChapter.tokensPerSec,
        durationSec: activeChapter.durationSec,
      };
      const nextParas = [...paras];
      nextParas[targetIdx] = rewritten;
      updateActiveChapter(
        {
          content: nextParas.join('\n\n'),
          snapshots: [snap, ...(activeChapter.snapshots || [])].slice(0, 12),
        },
        true
      );
      setCriticResult((prev) =>
        prev
          ? {
              ...prev,
              issues: prev.issues.filter((i) => i.id !== issue.id),
              ok: prev.issues.filter((i) => i.id !== issue.id).length === 0,
            }
          : null
      );
      showToast('已完成局部修正（修订前版本已自动存入右侧「版本」快照）');
    } catch (err: any) {
      showToast(`局部修正失败：${err?.message || '请稍后重试'}`);
    } finally {
      setFixingIssueId(null);
    }
  };

  const handleRestoreSnapshot = (snap: DraftSnapshot) => {
    if (isStreaming) return;
    updateActiveChapter(
      {
        content: snap.content,
        thinking: snap.thinking,
        modelId: snap.modelId,
        modelLabel: snap.modelLabel,
        styleLabel: snap.styleLabel,
        tokensPerSec: snap.tokensPerSec,
        durationSec: snap.durationSec,
      },
      true
    );
    setInspectorOpen(false);
    showToast(`已切换审阅「${snap.modelLabel}」${formatTime(snap.createdAt)} 版本`);
  };

  const handleCopyProse = async () => {
    if (!activeChapter?.content.trim()) return;
    const isShort = novel?.workMode === 'short';
    const heading = isShort ? novel?.title || '' : activeChapter.title;
    const attr = resolveModelAttribution(activeChapter.modelId, activeChapter.modelLabel, allTrainedModels);
    const declaration = `> 生成模型声明：${isShort ? '本文稿' : '本章'}由 ${attr.fullLabel} 生成`;
    const formatted = formatProseParagraphs(activeChapter.content);
    const body = heading
      ? `${heading}\n\n${declaration}\n\n${formatted}`
      : `${declaration}\n\n${formatted}`;
    try {
      await navigator.clipboard.writeText(body);
      setCopied(true);
      showToast(isShort ? '已复制短篇正文（含模型声明）' : '已复制本章正文（含模型声明）');
      setTimeout(() => setCopied(false), 1800);
    } catch {
      showToast('复制失败，请手动复制');
    }
  };

  const handleExportMarkdown = () => {
    if (!novel) return;
    const isShort = novel.workMode === 'short';
    let md = '';
    if (isShort) {
      const hasBody = Boolean(activeChapter?.content.trim());
      const attr = resolveModelAttribution(activeChapter?.modelId, activeChapter?.modelLabel, allTrainedModels);
      md = [
        `# ${novel.title}`,
        hasBody ? `\n> 生成模型声明：本文稿由 ${attr.fullLabel} 生成` : '',
        novel.theme ? `> 主旨：${novel.theme}` : '',
        '',
        formatProseParagraphs(activeChapter?.content || '') || '（待撰写）',
        '',
      ]
        .filter((line, idx, arr) => !(line === '' && arr[idx - 1] === ''))
        .join('\n');
    } else {
      const usedModels = Array.from(
        new Set(
          chapters
            .filter((c) => c.content.trim())
            .map((c) => resolveModelAttribution(c.modelId, c.modelLabel, allTrainedModels).fullLabel)
        )
      );
      md = [
        `# ${novel.title}`,
        usedModels.length > 0 ? `\n> 生成模型声明：本文稿由 ${usedModels.join('、')} 生成` : '',
        novel.theme ? `> 主旨：${novel.theme}` : '',
        '',
        ...chapters.flatMap((c) => {
          const chBody = formatProseParagraphs(c.content);
          const chAttr = resolveModelAttribution(c.modelId, c.modelLabel, allTrainedModels);
          return [
            `## ${c.title}`,
            ...(chBody ? [`> 生成模型：${chAttr.fullLabel}`] : []),
            '',
            chBody || '（待撰写）',
            '',
          ];
        }),
      ].join('\n');
    }
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${novel.title || 'edda-novel'}.md`;
    a.click();
    URL.revokeObjectURL(url);
    showToast(isShort ? '已导出短篇 Markdown 稿件（含模型声明）' : '已导出 Markdown 全书稿件（含模型声明）');
  };

  if (loading || !novel || !activeChapter) {
    return (
      <div className="page-loading">
        <span>正在载入创作空间…</span>
      </div>
    );
  }

  const isShortStory = novel.workMode === 'short';
  const charCount = countProseChars(activeChapter.content);
  const paragraphs = activeChapter.content
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);
  const hasDraft = paragraphs.length > 0;
  const primaryMode: 'write' | 'continue' = hasDraft ? 'continue' : 'write';
  const currentStyleLabel = params.customStyle.trim();
  const chapterModelAttr = resolveModelAttribution(
    activeChapter.modelId,
    activeChapter.modelLabel,
    allTrainedModels
  );

  return (
    <div className={`write-shell ${sidebarCollapsed ? 'is-sidebar-collapsed' : ''}`}>
      {mobileSidebarOpen && (
        <div
          className="inspector-backdrop"
          onClick={() => setMobileSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Left Clean Sidebar: Novels + Mode Switch + (Optional Chapters) + Story Memory */}
      <aside className={`sidebar ${mobileSidebarOpen ? 'is-mobile-open' : ''}`} aria-label={isShortStory ? '短篇文稿与设定' : '文稿与四层记忆设定'}>
        <div className="sidebar-subtop">
          <span className="side-title">
            我的文稿{novels.length > 1 ? ` · ${novels.length}` : ''}
          </span>
          <div className="sidebar-subtop-actions">
            <button
              type="button"
              className="link-btn"
              onClick={() => handleCreateNovel(isShortStory ? 'short' : 'long')}
              disabled={novelActionBusy || isStreaming}
              title={isShortStory ? '新增一篇独立短篇文稿' : '新增一部空白文稿（独立章节与四层记忆，方便测试不同风格）'}
            >
              <Plus size={12} style={{ verticalAlign: -1, marginRight: 2 }} />
              {isShortStory ? '新短篇' : '新文稿'}
            </button>
            <button
              type="button"
              className="icon-btn"
              onClick={() => {
                if (mobileSidebarOpen) setMobileSidebarOpen(false);
                else setSidebarCollapsed(true);
              }}
              aria-label="收起侧边栏"
              title="收起侧边栏"
            >
              <SidebarSimple size={15} />
            </button>
          </div>
        </div>

        <div className="sidebar-book-bar" ref={novelMenuRef}>
          <div className="book-switcher">
            <label className="sr-only" htmlFor="book-title">
              作品名称
            </label>
            <input
              ref={bookTitleRef}
              id="book-title"
              className="book-input"
              value={novel.title}
              onChange={(e) => {
                const nextTitle = e.target.value;
                updateNovelField({ title: nextTitle });
                if (isShortStory) updateActiveChapter({ title: nextTitle });
              }}
              placeholder={isShortStory ? '输入短篇标题…' : '输入作品名…'}
            />
            <button
              type="button"
              className={`book-switcher-btn ${novelMenuOpen ? 'is-open' : ''}`}
              onClick={() => setNovelMenuOpen((v) => !v)}
              aria-expanded={novelMenuOpen}
              aria-haspopup="listbox"
              aria-label="切换或管理文稿"
              title="切换文稿 / 新建长篇或短篇"
            >
              <CaretDown size={13} />
            </button>
          </div>

          <div className="segmented work-mode-switch" role="group" aria-label="创作体裁">
            <button
              type="button"
              className={`segmented-item ${!isShortStory ? 'is-active' : ''}`}
              onClick={() => handleToggleWorkMode('long')}
              disabled={isStreaming}
            >
              长篇连载
            </button>
            <button
              type="button"
              className={`segmented-item ${isShortStory ? 'is-active' : ''}`}
              onClick={() => handleToggleWorkMode('short')}
              disabled={isStreaming}
            >
              短篇小说
            </button>
          </div>

          {novelMenuOpen && (
            <div className="popover popover--novels" role="listbox" aria-label="切换文稿">
              <div className="popover-head">
                <span>全部文稿（{novels.length}）</span>
              </div>
              <div className="popover-list">
                {novels.map((item) => {
                  const isAct = item.id === novel.id;
                  const itemShort = item.workMode === 'short';
                  return (
                    <div
                      key={item.id}
                      role="option"
                      aria-selected={isAct}
                      tabIndex={0}
                      className={`option-row novel-option-row ${isAct ? 'is-selected' : ''}`}
                      onClick={() => handleSwitchNovel(item.id)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          handleSwitchNovel(item.id);
                        }
                      }}
                    >
                      <div className="option-top">
                        <span className="novel-option-title">{item.title || (itemShort ? '未命名短篇' : '未命名长篇')}</span>
                        <div className="novel-option-right">
                          {isAct && <Check size={13} />}
                          {novels.length > 1 && (
                            <button
                              type="button"
                              className="chapter-delete novel-option-delete"
                              onClick={(e) => handleDeleteNovel(item.id, e)}
                              aria-label={`删除文稿 ${item.title}`}
                              title="删除文稿"
                            >
                              <Trash size={12} />
                            </button>
                          )}
                        </div>
                      </div>
                      <span className="option-desc mono">
                        {(() => {
                          const baseMeta = itemShort
                            ? `短篇 · ${item.totalChars.toLocaleString()} 字`
                            : `长篇 · ${item.chapterCount} 章 · ${item.totalChars.toLocaleString()} 字`;
                          if (item.totalChars > 0 && (item.modelLabel || item.modelId)) {
                            const itemAttr = resolveModelAttribution(
                              item.modelId,
                              item.modelLabel,
                              allTrainedModels,
                              item.baseModel
                            );
                            return `${baseMeta} · ${itemAttr.shortName} 生成`;
                          }
                          return baseMeta;
                        })()}
                      </span>
                    </div>
                  );
                })}
              </div>
              <div className="popover-footer-split">
                <button
                  type="button"
                  className="popover-footer-action"
                  onClick={() => handleCreateNovel('long')}
                  disabled={novelActionBusy || isStreaming}
                >
                  <Plus size={13} />
                  <span>新建长篇</span>
                </button>
                <button
                  type="button"
                  className="popover-footer-action"
                  onClick={() => handleCreateNovel('short')}
                  disabled={novelActionBusy || isStreaming}
                >
                  <Plus size={13} />
                  <span>新建短篇</span>
                </button>
              </div>
            </div>
          )}
        </div>

        <div className="sidebar-scroll">
          {!isShortStory && (
            <div className="side-section">
              <div className="side-head">
                <h2 className="side-title">章节目录</h2>
                <button type="button" className="link-btn" onClick={handleAddChapter}>
                  <Plus size={12} style={{ verticalAlign: -1, marginRight: 2 }} />
                  新章
                </button>
              </div>

              <div className="chapter-list" role="list">
                {chapters.map((ch) => {
                  const isAct = ch.id === activeChapter.id;
                  const words = countProseChars(ch.content);
                  return (
                    <div
                      key={ch.id}
                      role="listitem"
                      tabIndex={0}
                      className={`chapter-item ${isAct ? 'is-active' : ''}`}
                      onClick={() => handleSelectChapter(ch.id)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          handleSelectChapter(ch.id);
                        }
                      }}
                    >
                      <div className="chapter-item-left">
                        <span className="chapter-num">{String(ch.number).padStart(2, '0')}</span>
                        <span className="chapter-label">{ch.title}</span>
                      </div>
                      <div className="chapter-item-right">
                        {words > 0 && <span className="chapter-words">{words}</span>}
                        {chapters.length > 1 && (
                          <button
                            type="button"
                            className="chapter-delete"
                            onClick={(e) => handleDeleteChapter(ch.id, e)}
                            aria-label={`删除${ch.title}`}
                          >
                            <Trash size={13} />
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Story Settings / 4-Layer Memory */}
          <div className="side-section">
            <div className="side-head">
              <h2 className="side-title">{isShortStory ? '短篇设定' : '四层长篇记忆'}</h2>
            </div>

            <div className="bible-card">
              <label className="bible-toggle">
                <span>{isShortStory ? '自动注入短篇设定' : '自动注入长篇记忆'}</span>
                <input
                  type="checkbox"
                  checked={novel.injectIntoPrompt}
                  onChange={(e) => updateNovelField({ injectIntoPrompt: e.target.checked })}
                />
              </label>

              {isShortStory ? (
                <div className="segmented" style={{ marginBottom: 10 }}>
                  <button
                    type="button"
                    className={`segmented-item ${memoryTab === 'theme' ? 'is-active' : ''}`}
                    onClick={() => setMemoryTab('theme')}
                  >
                    主旨与背景
                  </button>
                  <button
                    type="button"
                    className={`segmented-item ${memoryTab === 'chars' ? 'is-active' : ''}`}
                    onClick={() => setMemoryTab('chars')}
                  >
                    角色
                  </button>
                </div>
              ) : (
                <div className="segmented memory-tabs-5" style={{ marginBottom: 10 }}>
                  <button
                    type="button"
                    className={`segmented-item ${memoryTab === 'theme' ? 'is-active' : ''}`}
                    onClick={() => setMemoryTab('theme')}
                  >
                    主旨
                  </button>
                  <button
                    type="button"
                    className={`segmented-item ${memoryTab === 'roadmap' ? 'is-active' : ''}`}
                    onClick={() => setMemoryTab('roadmap')}
                  >
                    路线
                  </button>
                  <button
                    type="button"
                    className={`segmented-item ${memoryTab === 'chars' ? 'is-active' : ''}`}
                    onClick={() => setMemoryTab('chars')}
                  >
                    角色
                  </button>
                  <button
                    type="button"
                    className={`segmented-item ${memoryTab === 'foreshadow' ? 'is-active' : ''}`}
                    onClick={() => setMemoryTab('foreshadow')}
                  >
                    伏笔
                    {(novel.foreshadowingItems || []).some(
                      (f) =>
                        (f.status === 'open' || f.status === 'reinforced') &&
                        f.targetChapter !== null &&
                        f.targetChapter <= activeChapter.number
                    ) && <span className="status-dot status-dot--warn" style={{ marginLeft: 3 }} />}
                  </button>
                  <button
                    type="button"
                    className={`segmented-item ${memoryTab === 'ledger' ? 'is-active' : ''}`}
                    onClick={() => setMemoryTab('ledger')}
                  >
                    账本
                  </button>
                </div>
              )}

              {memoryTab === 'theme' && (
                <div className="form-stack">
                  <div className="field-group">
                    <label className="field-label" htmlFor="bible-theme">
                      {isShortStory ? '故事主旨与创作底线（可选）' : '全书主旨与不可违背底线（每次置顶）'}
                    </label>
                    <textarea
                      id="bible-theme"
                      className="minimal-textarea"
                      rows={3}
                      value={novel.theme || ''}
                      onChange={(e) => updateNovelField({ theme: e.target.value })}
                      placeholder="核心母题、主题立场、禁写雷区…"
                    />
                  </div>
                  <div className="field-group">
                    <label className="field-label" htmlFor="bible-world">
                      世界观与时代基调
                    </label>
                    <textarea
                      id="bible-world"
                      className="minimal-textarea"
                      rows={3}
                      value={novel.worldSetting}
                      onChange={(e) => updateNovelField({ worldSetting: e.target.value })}
                      placeholder="时代背景、地理风貌、核心规则…"
                    />
                  </div>
                  {!isShortStory && (
                    <div className="field-group">
                      <div className="field-label-row">
                        <span className="field-label">
                          L0 硬科幻公理 / 世界铁律 ({(novel.canonRules || []).length})
                        </span>
                        <button type="button" className="link-btn" onClick={handleAddCanonRule}>
                          <Plus size={11} style={{ marginRight: 2 }} />
                          加铁律
                        </button>
                      </div>
                      {(novel.canonRules || []).length === 0 ? (
                        <p className="field-hint" style={{ fontSize: 11.5 }}>
                          记录不可违背的物理/技术边界（如光速限制、能耗上限、核心装置代价），写前编译器按关键词自动注入相关铁律。
                        </p>
                      ) : (
                        <div className="roadmap-list">
                          {(novel.canonRules || []).map((rule) => (
                            <div key={rule.id} className="fs-card">
                              <div className="char-card-head">
                                <select
                                  className="minimal-input"
                                  style={{ height: 26, fontSize: 11, width: 82, flexShrink: 0, padding: '0 4px' }}
                                  value={rule.category}
                                  onChange={(e) =>
                                    handleUpdateCanonRule(rule.id, { category: e.target.value as CanonRuleCategory })
                                  }
                                >
                                  {(Object.keys(CANON_CAT_LABEL) as CanonRuleCategory[]).map((cat) => (
                                    <option key={cat} value={cat}>
                                      {CANON_CAT_LABEL[cat]}
                                    </option>
                                  ))}
                                </select>
                                <input
                                  className="minimal-input"
                                  style={{ height: 26, fontSize: 12, fontWeight: 600 }}
                                  value={rule.title}
                                  onChange={(e) => handleUpdateCanonRule(rule.id, { title: e.target.value })}
                                  placeholder="公理名（如：智子通信限制）"
                                />
                                <button
                                  type="button"
                                  className="icon-btn"
                                  style={{ width: 24, height: 24 }}
                                  onClick={() => handleDeleteCanonRule(rule.id)}
                                  aria-label="删除铁律"
                                >
                                  <Trash size={12} />
                                </button>
                              </div>
                              <input
                                className="minimal-input"
                                style={{ height: 26, fontSize: 11.5 }}
                                value={rule.content}
                                onChange={(e) => handleUpdateCanonRule(rule.id, { content: e.target.value })}
                                placeholder="不可违背的具体约束内容…"
                              />
                              <input
                                className="minimal-input"
                                style={{ height: 24, fontSize: 11 }}
                                value={rule.keywords}
                                onChange={(e) => handleUpdateCanonRule(rule.id, { keywords: e.target.value })}
                                placeholder="触发关键词（逗号分隔，如：通信, 光速, 信号）"
                              />
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                  <div className="bible-auto-box">
                    {!isShortStory && (
                      <label className="bible-toggle" style={{ marginBottom: 4 }}>
                        <span>写完 / 切章自动归档账本</span>
                        <input
                          type="checkbox"
                          checked={novel.autoArchive !== false}
                          onChange={(e) => updateNovelField({ autoArchive: e.target.checked })}
                        />
                      </label>
                    )}
                    <label className="bible-toggle" style={{ marginBottom: 0 }}>
                      <span>生成后自动防穿帮审校</span>
                      <input
                        type="checkbox"
                        checked={Boolean(novel.autoCritic)}
                        onChange={(e) => updateNovelField({ autoCritic: e.target.checked })}
                      />
                    </label>
                    <div className="field-hint" style={{ marginTop: 4, fontSize: 11 }}>
                      {editorBrain?.ready
                        ? `编辑脑：${editorBrain.model}（外部 API）· 正文：本地 14B`
                        : '编辑脑：本地推理卡（可在「节点与权限」接入 DeepSeek API 分离编辑与正文）'}
                    </div>
                  </div>
                </div>
              )}

              {!isShortStory && memoryTab === 'roadmap' && (
                <div className="form-stack">
                  <div className="field-group">
                    <div className="field-label-row">
                      <span className="field-label">L1 宏观卷/幕压缩摘要 ({(novel.arcs || []).length})</span>
                      <button type="button" className="link-btn" onClick={handleAddArc}>
                        + 加一幕
                      </button>
                    </div>
                    {(novel.arcs || []).length === 0 ? (
                      <p className="field-hint" style={{ fontSize: 11.5 }}>
                        写 5 万字时建议每 3–5 章设一幕并写 150 字卷摘要，远期章节会自动折叠成卷摘要注入，避免注意力被冲散。
                      </p>
                    ) : (
                      <div className="roadmap-list" style={{ marginBottom: 6 }}>
                        {(novel.arcs || []).map((arc) => (
                          <div key={arc.id} className="fs-card">
                            <div className="char-card-head">
                              <input
                                className="minimal-input"
                                style={{ height: 26, fontSize: 12, fontWeight: 600 }}
                                value={arc.title}
                                onChange={(e) => handleUpdateArc(arc.id, { title: e.target.value })}
                                placeholder={`第${arc.arcNumber}幕标题`}
                              />
                              <span className="fs-chap-inputs mono" style={{ flexShrink: 0 }}>
                                <input
                                  type="number"
                                  min={1}
                                  className="fs-mini-num"
                                  value={arc.startChapter}
                                  onChange={(e) =>
                                    handleUpdateArc(arc.id, { startChapter: Math.max(1, Number(e.target.value) || 1) })
                                  }
                                />
                                –
                                <input
                                  type="number"
                                  min={1}
                                  className="fs-mini-num"
                                  value={arc.endChapter}
                                  onChange={(e) =>
                                    handleUpdateArc(arc.id, { endChapter: Math.max(1, Number(e.target.value) || 1) })
                                  }
                                />
                                章
                              </span>
                              <button
                                type="button"
                                className="icon-btn"
                                style={{ width: 22, height: 22 }}
                                onClick={() => handleDeleteArc(arc.id)}
                                aria-label="删除幕"
                              >
                                <Trash size={11} />
                              </button>
                            </div>
                            <input
                              className="minimal-input"
                              style={{ height: 25, fontSize: 11.5 }}
                              value={arc.goal}
                              onChange={(e) => handleUpdateArc(arc.id, { goal: e.target.value })}
                              placeholder="本幕核心叙事目标…"
                            />
                            <textarea
                              className="minimal-textarea"
                              rows={2}
                              style={{ fontSize: 11.5 }}
                              value={arc.summary}
                              onChange={(e) => handleUpdateArc(arc.id, { summary: e.target.value })}
                              placeholder="写完本幕后填 150 字压缩卷摘要（替代远期逐章账本）…"
                            />
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="field-label-row">
                    <span className="field-label">分章路线图</span>
                    <div className="toolbar-group" style={{ gap: 6 }}>
                      <button
                        type="button"
                        className="link-btn"
                        disabled={isStreaming || isGeneratingRoadmap}
                        onClick={handleGenerateRoadmapAI}
                        title="按当前主旨与角色卡自动规划 10 章骨架与伏笔"
                      >
                        <MagicWand size={11} style={{ marginRight: 2, verticalAlign: -1 }} />
                        {isGeneratingRoadmap ? '规划中…' : 'AI 规划'}
                      </button>
                      {(novel.roadmap || []).length === 0 ? (
                        <button type="button" className="link-btn" onClick={handleInitTenChapterRoadmap}>
                          初始化10章
                        </button>
                      ) : (
                        <button type="button" className="link-btn" onClick={handleAddRoadmapSlot}>
                          + 加一章
                        </button>
                      )}
                    </div>
                  </div>

                  {(novel.roadmap || []).length === 0 ? (
                    <p className="field-hint">
                      为全书规划 10 章推进目标与「本章禁区」，写作时自动注入当前章目标、下章接口和第 10 章终局锚点，防止提前剧透或写歪。
                    </p>
                  ) : (
                    <div className="roadmap-list">
                      {(novel.roadmap || []).map((item) => {
                        const isCur = item.chapterNumber === activeChapter.number;
                        const isExp = expandedRoadmapNum === item.chapterNumber;
                        return (
                          <div key={item.chapterNumber} className={`roadmap-card ${isCur ? 'is-current' : ''}`}>
                            <button
                              type="button"
                              className="roadmap-card-head"
                              onClick={() => setExpandedRoadmapNum(isExp ? null : item.chapterNumber)}
                            >
                              <span className="roadmap-card-num mono">
                                {String(item.chapterNumber).padStart(2, '0')}
                              </span>
                              <span className="roadmap-card-title">
                                {item.title || item.goal || `第 ${item.chapterNumber} 章`}
                              </span>
                              <span className={`roadmap-status roadmap-status--${item.status}`}>
                                {item.status === 'done' ? '已完' : item.status === 'drafting' ? '在写' : '待写'}
                              </span>
                            </button>

                            {isExp && (
                              <div className="roadmap-card-body">
                                <input
                                  className="minimal-input"
                                  style={{ height: 27, fontSize: 12 }}
                                  value={item.title}
                                  onChange={(e) => handleUpdateRoadmapItem(item.chapterNumber, { title: e.target.value })}
                                  placeholder="章名（可选）"
                                />
                                <textarea
                                  className="minimal-textarea"
                                  rows={2}
                                  value={item.goal}
                                  onChange={(e) => handleUpdateRoadmapItem(item.chapterNumber, { goal: e.target.value })}
                                  placeholder="本章核心推进目标（30-60字）"
                                />
                                <input
                                  className="minimal-input"
                                  style={{ height: 27, fontSize: 12 }}
                                  value={item.forbidden}
                                  onChange={(e) => handleUpdateRoadmapItem(item.chapterNumber, { forbidden: e.target.value })}
                                  placeholder="本章禁区 / 暂不揭露（防提前剧透）"
                                />
                                <div className="field-label-row">
                                  <button
                                    type="button"
                                    className="link-btn"
                                    onClick={() =>
                                      handleUpdateRoadmapItem(item.chapterNumber, {
                                        status:
                                          item.status === 'planned'
                                            ? 'drafting'
                                            : item.status === 'drafting'
                                              ? 'done'
                                              : 'planned',
                                      })
                                    }
                                  >
                                    切换状态
                                  </button>
                                  {isCur && item.goal.trim() && (
                                    <button
                                      type="button"
                                      className="link-btn"
                                      onClick={() => {
                                        updateActiveChapter({ prompt: item.goal.trim() });
                                        showToast('已填入当前章节指令框');
                                      }}
                                    >
                                      填入本章指令
                                    </button>
                                  )}
                                </div>
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}

              {!isShortStory && memoryTab === 'foreshadow' && (
                <div className="form-stack">
                  <div className="field-label-row">
                    <span className="field-label">
                      伏笔回收状态机 ({(novel.foreshadowingItems || []).length})
                    </span>
                    <button type="button" className="link-btn" onClick={handleAddForeshadowing}>
                      <Plus size={12} style={{ marginRight: 2 }} />
                      埋新伏笔
                    </button>
                  </div>

                  {(novel.foreshadowingItems || []).length === 0 ? (
                    <p className="field-hint">
                      记录跨章伏笔的埋设章与目标回收章；到回收章自动置顶提醒，已回收条目会自动标记勿重复揭秘。归档章节时也会自动识别更新。
                    </p>
                  ) : (
                    <div className="roadmap-list">
                      {(novel.foreshadowingItems || []).map((item) => {
                        const isDueNow =
                          (item.status === 'open' || item.status === 'reinforced') &&
                          item.targetChapter === activeChapter.number;
                        const isOverdue =
                          (item.status === 'open' || item.status === 'reinforced') &&
                          item.targetChapter !== null &&
                          item.targetChapter < activeChapter.number;
                        return (
                          <div key={item.id} className="fs-card">
                            <div className="char-card-head">
                              <input
                                className="minimal-input"
                                style={{ height: 27, fontSize: 12, fontWeight: 600 }}
                                value={item.title}
                                onChange={(e) => handleUpdateForeshadowing(item.id, { title: e.target.value })}
                                placeholder="伏笔短标题"
                              />
                              <button
                                type="button"
                                className="icon-btn"
                                style={{ width: 24, height: 24 }}
                                onClick={() => handleDeleteForeshadowing(item.id)}
                                aria-label="删除伏笔"
                              >
                                <Trash size={12} />
                              </button>
                            </div>
                            <div className="fs-meta-row">
                              <button
                                type="button"
                                className={`fs-status-pill fs-status-pill--${item.status}`}
                                onClick={() => handleCycleForeshadowingStatus(item)}
                                title="点击切换伏笔状态"
                              >
                                {FORESHADOW_STATUS_LABEL[item.status]}
                              </button>
                              {isDueNow && <span className="fs-alert fs-alert--due">本章必收</span>}
                              {isOverdue && <span className="fs-alert fs-alert--over">超期未收</span>}
                              <span className="fs-chap-inputs mono">
                                第
                                <input
                                  type="number"
                                  min={1}
                                  className="fs-mini-num"
                                  value={item.plantedChapter}
                                  onChange={(e) =>
                                    handleUpdateForeshadowing(item.id, {
                                      plantedChapter: Math.max(1, Number(e.target.value) || 1),
                                    })
                                  }
                                />
                                埋 → 第
                                <input
                                  type="number"
                                  min={1}
                                  className="fs-mini-num"
                                  value={item.targetChapter ?? ''}
                                  placeholder="?"
                                  onChange={(e) =>
                                    handleUpdateForeshadowing(item.id, {
                                      targetChapter: e.target.value ? Math.max(1, Number(e.target.value)) : null,
                                    })
                                  }
                                />
                                收
                              </span>
                            </div>
                            <input
                              className="minimal-input"
                              style={{ height: 26, fontSize: 11.5 }}
                              value={item.detail}
                              onChange={(e) => handleUpdateForeshadowing(item.id, { detail: e.target.value })}
                              placeholder="埋设细节 / 回收说明"
                            />
                          </div>
                        );
                      })}
                    </div>
                  )}

                  <div className="field-label-row" style={{ marginTop: 10 }}>
                    <span className="field-label">
                      L2 信息差矩阵：谁知道什么 ({(novel.epistemicFacts || []).length})
                    </span>
                    <button type="button" className="link-btn" onClick={handleAddEpistemicFact}>
                      <Plus size={11} style={{ marginRight: 2 }} />
                      加秘密
                    </button>
                  </div>
                  {(novel.epistemicFacts || []).length === 0 ? (
                    <p className="field-hint" style={{ fontSize: 11.5 }}>
                      记录关键机密的“已知角色”与“不知情角色”，防止未在场人物突然未卜先知穿帮。归档章节时也会自动抽取更新。
                    </p>
                  ) : (
                    <div className="roadmap-list">
                      {(novel.epistemicFacts || []).map((ef) => (
                        <div key={ef.id} className="fs-card">
                          <div className="char-card-head">
                            <input
                              className="minimal-input"
                              style={{ height: 26, fontSize: 12, fontWeight: 600 }}
                              value={ef.factKey}
                              onChange={(e) => handleUpdateEpistemicFact(ef.id, { factKey: e.target.value })}
                              placeholder="秘密/事实短名"
                            />
                            <button
                              type="button"
                              className="icon-btn"
                              style={{ width: 22, height: 22 }}
                              onClick={() => handleDeleteEpistemicFact(ef.id)}
                              aria-label="删除信息差条目"
                            >
                              <Trash size={11} />
                            </button>
                          </div>
                          <input
                            className="minimal-input"
                            style={{ height: 25, fontSize: 11.5 }}
                            value={ef.factSummary}
                            onChange={(e) => handleUpdateEpistemicFact(ef.id, { factSummary: e.target.value })}
                            placeholder="一句话事实内容"
                          />
                          <input
                            className="minimal-input"
                            style={{ height: 24, fontSize: 11 }}
                            value={(ef.knownBy || []).join('、')}
                            onChange={(e) =>
                              handleUpdateEpistemicFact(ef.id, {
                                knownBy: e.target.value.split(/[,，、;；]+/).map((s) => s.trim()).filter(Boolean),
                              })
                            }
                            placeholder="已知角色（顿号分隔）"
                          />
                          <input
                            className="minimal-input"
                            style={{ height: 24, fontSize: 11 }}
                            value={(ef.unknownBy || []).join('、')}
                            onChange={(e) =>
                              handleUpdateEpistemicFact(ef.id, {
                                unknownBy: e.target.value.split(/[,，、;；]+/).map((s) => s.trim()).filter(Boolean),
                              })
                            }
                            placeholder="明确不知情角色（严禁穿帮，顿号分隔）"
                          />
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {memoryTab === 'chars' && (
                <div className="form-stack">
                  <div className="field-label-row">
                    <span className="field-label">结构化角色状态卡</span>
                    <button type="button" className="link-btn" onClick={handleAddCharacterCard}>
                      <Plus size={12} style={{ marginRight: 2 }} />
                      新增角色
                    </button>
                  </div>

                  {(!novel.characterCards || novel.characterCards.length === 0) && (
                    <p className="field-hint">
                      为每个核心人物建卡，固定性格底线与口癖，写完章节后会自动同步动态状态。
                    </p>
                  )}

                  {(novel.characterCards || []).map((card) => (
                    <div key={card.id} className="char-card-editor">
                      <div className="char-card-head">
                        <input
                          className="minimal-input"
                          style={{ height: 28, fontWeight: 600 }}
                          value={card.name}
                          onChange={(e) => handleUpdateCharacterCard(card.id, { name: e.target.value })}
                          placeholder="角色姓名"
                        />
                        <button
                          type="button"
                          className="icon-btn"
                          style={{ width: 26, height: 26 }}
                          onClick={() => handleDeleteCharacterCard(card.id)}
                          aria-label="删除角色卡"
                        >
                          <Trash size={12} />
                        </button>
                      </div>
                      <input
                        className="minimal-input"
                        style={{ height: 28, fontSize: 12 }}
                        value={card.coreTraits}
                        onChange={(e) => handleUpdateCharacterCard(card.id, { coreTraits: e.target.value })}
                        placeholder="性格底线（不 OOC 锚点）"
                      />
                      <input
                        className="minimal-input"
                        style={{ height: 28, fontSize: 12 }}
                        value={card.speechStyle}
                        onChange={(e) => handleUpdateCharacterCard(card.id, { speechStyle: e.target.value })}
                        placeholder="说话习惯 / 口癖"
                      />
                      <input
                        className="minimal-input"
                        style={{ height: 28, fontSize: 12 }}
                        value={card.currentState}
                        onChange={(e) => handleUpdateCharacterCard(card.id, { currentState: e.target.value })}
                        placeholder="当前处境与心理状态"
                      />
                      <input
                        className="minimal-input"
                        style={{ height: 28, fontSize: 12 }}
                        value={card.relationships}
                        onChange={(e) => handleUpdateCharacterCard(card.id, { relationships: e.target.value })}
                        placeholder="关键人物关系"
                      />
                    </div>
                  ))}
                </div>
              )}

              {!isShortStory && memoryTab === 'ledger' && (
                <div className="form-stack">
                  <div className="field-label-row">
                    <span className="field-label">第 {activeChapter.number} 章事件账本</span>
                    <button
                      type="button"
                      className="link-btn"
                      disabled={!activeChapter.content.trim() || isStreaming || isSummarizing}
                      onClick={handleExtractChapterMemory}
                    >
                      {isSummarizing ? '提炼中…' : 'AI 提炼并更新角色'}
                    </button>
                  </div>
                  <textarea
                    className="minimal-textarea"
                    rows={3}
                    value={activeChapter.summary || ''}
                    onChange={(e) => updateActiveChapter({ summary: e.target.value })}
                    placeholder="250-350 字本章关键事件与关系变动（写入后续章节前情账本）…"
                  />
                  <div className="field-group">
                    <label className="field-label">本章伏笔与未解悬念</label>
                    <textarea
                      className="minimal-textarea"
                      rows={2}
                      value={activeChapter.foreshadowing || ''}
                      onChange={(e) => updateActiveChapter({ foreshadowing: e.target.value })}
                      placeholder="埋设或回收的伏笔线索…"
                    />
                  </div>
                  {earlierChaptersWithLedger.length > 0 && (
                    <div className="ledger-history">
                      <span className="field-label">前序已归档（{earlierChaptersWithLedger.length} 章）</span>
                      {earlierChaptersWithLedger.map((c) => (
                        <div key={c.id} className="ledger-history-row">
                          <strong>第{c.number}章</strong>
                          <span>{c.summary || c.foreshadowing}</span>
                        </div>
                      ))}
                    </div>
                  )}

                  <div className="field-label-row" style={{ marginTop: 8 }}>
                    <span className="field-label">
                      L2 时间线与关键物件 ({(novel.timelineEvents || []).length})
                    </span>
                    <button type="button" className="link-btn" onClick={handleAddTimelineEvent}>
                      <Plus size={11} style={{ marginRight: 2 }} />
                      加节点
                    </button>
                  </div>
                  {(novel.timelineEvents || []).length > 0 && (
                    <div className="roadmap-list">
                      {(novel.timelineEvents || []).slice(-10).map((ev) => (
                        <div key={ev.id} className="fs-card">
                          <div className="char-card-head">
                            <span className="model-tag mono" style={{ flexShrink: 0 }}>
                              第{ev.chapterNumber}章
                            </span>
                            <input
                              className="minimal-input"
                              style={{ height: 24, fontSize: 11 }}
                              value={ev.storyTime}
                              onChange={(e) => handleUpdateTimelineEvent(ev.id, { storyTime: e.target.value })}
                              placeholder="故事时间点"
                            />
                            <input
                              className="minimal-input"
                              style={{ height: 24, fontSize: 11 }}
                              value={ev.location}
                              onChange={(e) => handleUpdateTimelineEvent(ev.id, { location: e.target.value })}
                              placeholder="地点"
                            />
                            <button
                              type="button"
                              className="icon-btn"
                              style={{ width: 22, height: 22 }}
                              onClick={() => handleDeleteTimelineEvent(ev.id)}
                              aria-label="删除时间线节点"
                            >
                              <Trash size={11} />
                            </button>
                          </div>
                          <input
                            className="minimal-input"
                            style={{ height: 25, fontSize: 11.5 }}
                            value={ev.summary}
                            onChange={(e) => handleUpdateTimelineEvent(ev.id, { summary: e.target.value })}
                            placeholder="不可逆关键事件描述…"
                          />
                          <input
                            className="minimal-input"
                            style={{ height: 24, fontSize: 11 }}
                            value={(ev.keyItems || []).join('、')}
                            onChange={(e) =>
                              handleUpdateTimelineEvent(ev.id, {
                                keyItems: e.target.value.split(/[,，、;；]+/).map((s) => s.trim()).filter(Boolean),
                              })
                            }
                            placeholder="涉及物件/数据归属（顿号分隔）"
                          />
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      </aside>

      {/* Main Writing Stage */}
      <main className="main-stage">
        <div className="subbar">
          <div className="topbar-left">
            {sidebarCollapsed && (
              <button
                type="button"
                className="icon-btn"
                onClick={() => setSidebarCollapsed(false)}
                aria-label="展开侧边栏"
                title="展开侧边栏"
              >
                <SidebarSimple size={16} />
              </button>
            )}
            <button
              type="button"
              className="icon-btn mobile-only"
              onClick={() => setMobileSidebarOpen(true)}
              aria-label="打开章节列表"
            >
              <SidebarSimple size={16} />
            </button>

            {/* Unrestricted Base Model + Team Trained Models Switcher */}
            <div className="popover-anchor" ref={modelMenuRef}>
              <button
                type="button"
                className="model-pill"
                onClick={() => setModelMenuOpen((v) => !v)}
                aria-expanded={modelMenuOpen}
                aria-haspopup="listbox"
              >
                <span
                  className={`status-dot ${
                    currentModelDisplay.compatibleOnline ? 'status-dot--ok' : 'status-dot--warn'
                  }`}
                />
                <span className="model-pill-name">{currentModelDisplay.label}</span>
                <span
                  className={`model-tag ${
                    currentModelDisplay.kind !== 'base' ? 'model-tag--lora' : ''
                  }`}
                >
                  {currentModelDisplay.badge}
                </span>
                <CaretDown size={13} style={{ color: 'var(--text-muted)' }} />
              </button>

              {modelMenuOpen && (
                <div className="popover popover--models" role="listbox" aria-label="选择推理底座或团队训练模型">
                  <div className="popover-head">
                    <span>选择底座或团队训练模型</span>
                    <button type="button" className="link-btn" onClick={() => onRefreshModels()}>
                      <ArrowsClockwise size={12} style={{ verticalAlign: -1, marginRight: 3 }} />
                      刷新
                    </button>
                  </div>

                  <div className="popover-list">
                    <div className="popover-group-label">在线底座与自由切换</div>
                    <button
                      type="button"
                      role="option"
                      aria-selected={currentModelDisplay.kind === 'base' && currentModelDisplay.id === activeBaseModel}
                      className={`option-row ${
                        currentModelDisplay.kind === 'base' && currentModelDisplay.id === activeBaseModel
                          ? 'is-selected'
                          : ''
                      }`}
                      onClick={() => handlePickBaseModel(activeBaseModel)}
                    >
                      <div className="option-top">
                        <span className="option-top-left">
                          <span>{activeBaseModel.split('/').pop()}</span>
                          <span className="model-tag">当前底座</span>
                        </span>
                        <span
                          className={`option-status ${
                            modelsData?.connected ? 'option-status--ok' : 'option-status--warn'
                          }`}
                        >
                          {modelsData?.connected ? '在线就绪' : '等待 GPU'}
                        </span>
                      </div>
                      <span className="option-meta">{activeBaseModel}</span>
                    </button>

                    <div className="custom-base-row">
                      <input
                        className="minimal-input mono"
                        style={{ height: 30, fontSize: 12 }}
                        value={customBaseInput}
                        onChange={(e) => setCustomBaseInput(e.target.value)}
                        placeholder="输入任意 HF 底座 ID 热换…"
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') {
                            e.preventDefault();
                            handlePickBaseModel(customBaseInput);
                          }
                        }}
                      />
                      <button
                        type="button"
                        className="btn"
                        style={{ height: 30 }}
                        disabled={!customBaseInput.trim() || switchingModel}
                        onClick={() => handlePickBaseModel(customBaseInput)}
                      >
                        切换
                      </button>
                    </div>

                    <div className="popover-group-label">
                      <Users size={11} style={{ verticalAlign: -1, marginRight: 4 }} />
                      团队训练模型（{allTrainedModels.length}）
                    </div>

                    {allTrainedModels.length === 0 ? (
                      <div className="popover-hint">
                        还没有训练产出的模型。去「训练」完成一次微调后，全员都能直接在这里调用。
                      </div>
                    ) : (
                      allTrainedModels.map((ad) => {
                        const statusText = ad.mounted
                          ? '已挂载'
                          : ad.compatibleOnline
                            ? '同底座秒挂'
                            : ad.artifactType === 'full'
                              ? '点此加载全参'
                              : '需切换底座';
                        return (
                          <button
                            key={ad.id}
                            type="button"
                            role="option"
                            aria-selected={currentModelDisplay.id === ad.adapterKey}
                            className={`option-row ${
                              currentModelDisplay.id === ad.adapterKey ? 'is-selected' : ''
                            }`}
                            onClick={() => handlePickTrainedModel(ad)}
                          >
                            <div className="option-top">
                              <span className="option-top-left">
                                <span>{ad.name}</span>
                                <span className="model-tag model-tag--lora">
                                  {METHOD_BADGE[ad.trainMethod] || ad.trainMethod}
                                </span>
                                <span className="model-tag">
                                  {ad.ownerName}{ad.isOwner ? '（我）' : ''}
                                </span>
                              </span>
                              <span
                                className={`option-status ${
                                  ad.mounted || ad.compatibleOnline
                                    ? 'option-status--ok'
                                    : 'option-status--warn'
                                }`}
                              >
                                {statusText}
                              </span>
                            </div>
                            <span className="option-meta">
                              底座 {ad.baseModel}
                              {ad.finalLoss != null ? ` · loss ${ad.finalLoss.toFixed(3)}` : ''}
                            </span>
                          </button>
                        );
                      })
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>

          <div className="topbar-right">
            <button
              type="button"
              className={`btn btn--ghost ${inspectorOpen ? 'is-active' : ''}`}
              onClick={() => setInspectorOpen((v) => !v)}
              aria-expanded={inspectorOpen}
            >
              <ClockCounterClockwise size={15} />
              <span className="desktop-text">版本与记忆</span>
              {(activeChapter.snapshots?.length || 0) > 0 && (
                <span className="badge-count">{activeChapter.snapshots.length}</span>
              )}
            </button>
          </div>
        </div>

        {/* Central Reading Canvas */}
        <div className="reader-scroll" ref={readerScrollRef}>
          <div className="reader-inner">
            <div className="chapter-top">
              <label className="sr-only" htmlFor="chapter-title">
                {isShortStory ? '短篇标题' : '章节标题'}
              </label>
              <input
                id="chapter-title"
                className="chapter-title-input"
                value={isShortStory ? novel.title : activeChapter.title}
                onChange={(e) => {
                  const val = e.target.value;
                  if (isShortStory) {
                    updateNovelField({ title: val });
                    updateActiveChapter({ title: val });
                  } else {
                    updateActiveChapter({ title: val });
                  }
                }}
                placeholder={isShortStory ? '输入短篇小说标题…' : '输入章节标题…'}
              />
              <div className="chapter-meta">
                {(hasDraft || isStreaming) && (
                  <span
                    className="chapter-model-pill"
                    title={`${isShortStory ? '本文稿' : '本章'}由 ${chapterModelAttr.fullLabel} 生成`}
                  >
                    由 {chapterModelAttr.fullLabel} 生成
                  </span>
                )}
                {charCount > 0 && (
                  <span className="tabular">
                    {params.targetWords >= 2500 ? `${charCount} / ${params.targetWords} 字` : `${charCount} 字`}
                  </span>
                )}
                {isStreaming && liveTokens > 0 && <span className="mono">{liveTokens} tok</span>}
                {!isStreaming && activeChapter.tokensPerSec && (
                  <span className="mono">{activeChapter.tokensPerSec} tok/s</span>
                )}
              </div>
            </div>

            {errorMsg && (
              <div className="error-card" role="alert">
                <div style={{ display: 'flex', gap: 10 }}>
                  <WarningCircle size={18} style={{ color: 'var(--status-error)', flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong>生成受阻</strong>
                    <span>{errorMsg}</span>
                  </div>
                </div>
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => setErrorMsg(null)}
                  aria-label="关闭提示"
                >
                  <X size={14} />
                </button>
              </div>
            )}

            {activeChapter.thinking && (
              <div className="think-card">
                <button
                  type="button"
                  className="think-trigger"
                  onClick={() => setThinkingOpen((v) => !v)}
                  aria-expanded={thinkingOpen}
                >
                  <span className="think-trigger-left">
                    {thinkingOpen ? <CaretDown size={13} /> : <CaretRight size={13} />}
                    <Brain size={14} />
                    <span>
                      {isStreaming && !hasDraft
                        ? '正在推演叙事与构思…'
                        : `构思过程（${countProseChars(activeChapter.thinking)} 字）`}
                    </span>
                  </span>
                </button>
                {thinkingOpen && <div className="think-body">{activeChapter.thinking}</div>}
              </div>
            )}

            {hasDraft ? (
              <article className="prose" aria-live="polite">
                {paragraphs.map((para, idx) => (
                  <p key={idx}>
                    {para}
                    {isStreaming && idx === paragraphs.length - 1 && (
                      <span className="stream-caret" aria-hidden="true" />
                    )}
                  </p>
                ))}
              </article>
            ) : isStreaming ? (
              <div className="waiting-card" aria-live="polite">
                <span className="status-dot status-dot--streaming" />
                <span>
                  {beatProgress?.stage === 'planning'
                    ? `正在规划 ${beatProgress.total} 幕连贯节奏（目标 ${params.targetWords} 字）…`
                    : activeChapter.thinking
                      ? '已完成叙事构思，即将落笔正文…'
                      : `正在调用 ${currentModelDisplay.label}…`}
                </span>
              </div>
            ) : (
              <section className="empty-state">
                <p className="empty-desc">
                  {isShortStory
                    ? '短篇模式：直接在下方输入故事梗概、核心冲突与写作要求即可一次生成完整短篇；如需加长篇幅，也可点「继续往下写」无缝续写至结局。'
                    : '在下方输入本章剧情细纲或场次指令即可开始生成。写长篇（每章 6000–8000 字）可在左侧按需填写「主旨」与「角色卡」，按 1800–2500 字/场分 3–4 次续写，写完本章后点「归档本章记忆」同步账本与角色状态。'}
                </p>
              </section>
            )}

            {hasDraft && !isStreaming && (
              <div className="prose-attribution">
                <span>
                  生成模型声明：{isShortStory ? '本文稿' : '本章'}由 <strong>{chapterModelAttr.fullLabel}</strong> 生成
                </span>
              </div>
            )}

            {hasDraft && !isStreaming && (
              <div className="prose-toolbar">
                <div className="toolbar-group">
                  <button type="button" className="btn" onClick={() => handleGenerate('continue')}>
                    <Sparkle size={14} />
                    {isShortStory ? '继续往下写' : '顺接下一场'}
                  </button>
                  <button
                    type="button"
                    className="btn btn--ghost"
                    onClick={() => handleGenerate('write')}
                  >
                    {isShortStory ? '重新生成' : '重写本章'}
                  </button>
                </div>
                <div className="toolbar-group">
                  <button type="button" className="btn btn--ghost" onClick={handleCopyProse}>
                    {copied ? <Check size={14} /> : <Copy size={14} />}
                    {copied ? '已复制' : '复制正文'}
                  </button>
                  <button
                    type="button"
                    className="btn btn--ghost"
                    onClick={() => runConsistencyCritic(activeChapter, { silent: false })}
                    disabled={isCritiquing}
                    title={isShortStory ? '对照短篇设定与人物卡检查逻辑与细节穿帮' : '对照主旨、禁区、角色卡、伏笔与前序账本检查 5 类硬穿帮'}
                  >
                    <ShieldCheck size={14} />
                    {isCritiquing ? '审校中…' : '防穿帮审校'}
                  </button>
                  {!isShortStory && (
                    <button
                      type="button"
                      className="btn btn--ghost"
                      onClick={handleExtractChapterMemory}
                      disabled={isSummarizing}
                    >
                      <BookOpenText size={14} />
                      {isSummarizing ? '归档中…' : '归档本章记忆'}
                    </button>
                  )}
                  <button type="button" className="btn btn--ghost" onClick={handleExportMarkdown}>
                    <DownloadSimple size={14} />
                    导出
                  </button>
                </div>
              </div>
            )}

            {pendingMemoryDiff && pendingMemoryDiff.chapterId === activeChapter.id && (
              <section className="critic-panel" aria-label="写后四层记忆增量审核">
                <div className="critic-head">
                  <div className="toolbar-group" style={{ gap: 7 }}>
                    <BookOpenText size={15} style={{ color: 'var(--accent)' }} />
                    <strong className="critic-title">
                      第 {pendingMemoryDiff.chapterNumber} 章记忆增量待确认（{pendingMemoryDiff.model} 抽取）
                    </strong>
                    <span className="panel-meta">核对无误后入库，防止误抽取滚雪球污染后续章节</span>
                  </div>
                  <button
                    type="button"
                    className="icon-btn"
                    style={{ width: 26, height: 26 }}
                    onClick={() => setPendingMemoryDiff(null)}
                    aria-label="放弃本次增量"
                  >
                    <X size={13} />
                  </button>
                </div>

                <div className="form-stack" style={{ padding: '10px 14px 14px' }}>
                  <div className="field-group">
                    <label className="field-label">本章客观事实账本（可先手动修正）</label>
                    <textarea
                      className="minimal-textarea"
                      rows={3}
                      value={pendingMemoryDiff.diff.summary}
                      onChange={(e) =>
                        setPendingMemoryDiff((prev) =>
                          prev ? { ...prev, diff: { ...prev.diff, summary: e.target.value } } : null
                        )
                      }
                    />
                  </div>
                  {pendingMemoryDiff.diff.characterUpdates.length > 0 && (
                    <div className="subpanel">
                      <span className="field-label">角色动态状态更新（静态性格底线已锁定不改）</span>
                      {pendingMemoryDiff.diff.characterUpdates.map((cu, idx) => (
                        <p key={idx} className="field-hint" style={{ margin: '4px 0 0' }}>
                          <strong>{cu.name}</strong>：{cu.currentState}
                          {cu.relationships ? `｜关系：${cu.relationships}` : ''}
                        </p>
                      ))}
                    </div>
                  )}
                  {(pendingMemoryDiff.diff.foreshadowingUpdates.length > 0 ||
                    pendingMemoryDiff.diff.newForeshadowing.length > 0) && (
                    <div className="subpanel">
                      <span className="field-label">伏笔状态流转</span>
                      {pendingMemoryDiff.diff.foreshadowingUpdates.map((fu, idx) => (
                        <p key={`u-${idx}`} className="field-hint" style={{ margin: '4px 0 0' }}>
                          [{fu.status === 'resolved' ? '已回收' : '呼应'}] {fu.title}：{fu.resolutionNote}
                        </p>
                      ))}
                      {pendingMemoryDiff.diff.newForeshadowing.map((nf, idx) => (
                        <p key={`n-${idx}`} className="field-hint" style={{ margin: '4px 0 0' }}>
                          [新埋伏笔] {nf.title}：{nf.detail}
                        </p>
                      ))}
                    </div>
                  )}
                  {pendingMemoryDiff.diff.epistemicUpdates.length > 0 && (
                    <div className="subpanel">
                      <span className="field-label">信息差矩阵更新（谁知道 / 谁不知情）</span>
                      {pendingMemoryDiff.diff.epistemicUpdates.map((ep, idx) => (
                        <p key={idx} className="field-hint" style={{ margin: '4px 0 0' }}>
                          <strong>{ep.factKey}</strong>：{ep.factSummary}（已知：{(ep.knownBy || []).join('、') || '—'}｜不知：{(ep.unknownBy || []).join('、') || '—'}）
                        </p>
                      ))}
                    </div>
                  )}
                  {pendingMemoryDiff.diff.timelineEvents.length > 0 && (
                    <div className="subpanel">
                      <span className="field-label">时间线与物件节点</span>
                      {pendingMemoryDiff.diff.timelineEvents.map((ev, idx) => (
                        <p key={idx} className="field-hint" style={{ margin: '4px 0 0' }}>
                          [{ev.storyTime || '未标时间'}{ev.location ? `·${ev.location}` : ''}] {ev.summary}
                          {ev.keyItems?.length ? `（物件：${ev.keyItems.join('/')}）` : ''}
                        </p>
                      ))}
                    </div>
                  )}
                  <div className="toolbar-group">
                    <button
                      type="button"
                      className="btn btn--primary"
                      disabled={applyingMemoryDiff}
                      onClick={() =>
                        applyMemoryDiffNow(
                          pendingMemoryDiff.chapterId,
                          pendingMemoryDiff.diff,
                          false,
                          pendingMemoryDiff.contentVersion
                        )
                      }
                    >
                      <Check size={13} />
                      <span>{applyingMemoryDiff ? '正在写入并更新索引…' : '确认写入四层记忆库'}</span>
                    </button>
                    <button
                      type="button"
                      className="btn btn--ghost"
                      disabled={applyingMemoryDiff}
                      onClick={() => setPendingMemoryDiff(null)}
                    >
                      取消
                    </button>
                  </div>
                </div>
              </section>
            )}

            {criticResult && criticResult.chapterId === activeChapter.id && (
              <section className="critic-panel" aria-label="写后防穿帮审校结果">
                <div className="critic-head">
                  <div className="toolbar-group" style={{ gap: 7 }}>
                    <ShieldCheck
                      size={15}
                      style={{ color: criticResult.ok ? 'var(--status-online, #1b7352)' : 'var(--status-error)' }}
                    />
                    <strong className="critic-title">
                      {criticResult.ok ? '防穿帮审校通过' : `防穿帮审校发现 ${criticResult.issues.length} 处潜在冲突`}
                    </strong>
                    <span className="panel-meta">{criticResult.summary}</span>
                  </div>
                  <button
                    type="button"
                    className="icon-btn"
                    style={{ width: 26, height: 26 }}
                    onClick={() => setCriticResult(null)}
                    aria-label="收起审校结果"
                  >
                    <X size={13} />
                  </button>
                </div>

                {criticResult.issues.length > 0 && (
                  <div className="critic-list">
                    {criticResult.issues.map((iss) => (
                      <div key={iss.id} className="critic-issue-card">
                        <div className="critic-issue-top">
                          <div className="toolbar-group" style={{ gap: 6 }}>
                            <span className={`critic-sev critic-sev--${iss.severity}`}>
                              {iss.severity === 'high' ? '高危' : '提示'}
                            </span>
                            <span className="model-tag">{CRITIC_CATEGORY_LABEL[iss.category]}</span>
                            <span className="panel-meta">依据：{iss.conflictSource}</span>
                          </div>
                          <button
                            type="button"
                            className="btn"
                            style={{ height: 26, padding: '0 10px', fontSize: 11.5 }}
                            disabled={Boolean(fixingIssueId) || isStreaming}
                            onClick={() => handleFixConsistencyIssue(iss)}
                          >
                            <MagicWand size={12} />
                            <span>{fixingIssueId === iss.id ? '修正中…' : '一键局部修正'}</span>
                          </button>
                        </div>
                        {iss.quote && <blockquote className="critic-quote">「{iss.quote}」</blockquote>}
                        <p className="critic-reason">{iss.reason}</p>
                        {iss.suggestion && <p className="critic-suggest">建议：{iss.suggestion}</p>}
                      </div>
                    ))}
                  </div>
                )}
              </section>
            )}
          </div>
        </div>

        {/* Floating Minimalist Bottom Composer */}
        <section className="composer-dock" aria-label="章节写作指令">
          <div className="composer-card">
            <label className="sr-only" htmlFor="chapter-prompt">
              剧情细纲与指令
            </label>
            <textarea
              ref={promptRef}
              id="chapter-prompt"
              className="composer-textarea"
              rows={2}
              value={activeChapter.prompt}
              onChange={(e) => updateActiveChapter({ prompt: e.target.value })}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                  e.preventDefault();
                  handleGenerate(primaryMode);
                }
              }}
              placeholder={
                hasDraft
                  ? isShortStory
                    ? '输入接下来的情节走向，点击继续往下写（⌘/Ctrl + Enter）；留空将顺接当前文风自然收束…'
                    : '输入下一场戏的剧情走向，点击续写（⌘/Ctrl + Enter）；留空将顺接当前文风继续写…'
                  : isShortStory
                    ? '输入短篇故事梗概、核心冲突、人物与氛围要求…（⌘/Ctrl + Enter 直接生成完整短篇）'
                    : '输入本场剧情细纲、冲突推进与出场人物提示…（⌘/Ctrl + Enter 开始生成）'
              }
              disabled={isStreaming}
            />

            {isStreaming && beatProgress ? (
              <div className="scene-hint-bar scene-hint-bar--live" aria-live="polite">
                <span className="status-dot status-dot--streaming" />
                <span className="tabular">
                  {beatProgress.stage === 'planning'
                    ? `正在规划 ${beatProgress.total} 幕连贯场次（目标 ${params.targetWords} 字）…`
                    : `分幕接写中：第 ${beatProgress.index} / ${beatProgress.total} 幕 · ${beatProgress.title}（已写 ${charCount} / ${params.targetWords} 字）`}
                </span>
              </div>
            ) : params.targetWords >= 2500 ? (
              <div className="scene-hint-bar tabular">
                {params.autoExpand
                  ? `分幕达标（目标 ${params.targetWords} 字）：点击生成后自动拆 ${recommendBeatCount(params.targetWords)} 幕逐段无缝接写，避免单轮提前收尾；当前已写 ${charCount} 字。`
                  : `单轮直出（目标 ${params.targetWords} 字）：已关闭自动分幕；当前已写 ${charCount} 字。`}
              </div>
            ) : null}

            {styleInputOpen && (
              <div className="custom-style-box" style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                <input
                  className="minimal-input"
                  style={{ flex: 1 }}
                  value={params.customStyle}
                  onChange={(e) => {
                    const val = e.target.value;
                    setParams((p) => ({ ...p, styleId: val.trim() ? 'custom' : '', customStyle: val }));
                    updateActiveChapter({ styleId: val.trim() ? 'custom' : '', styleLabel: val.trim() });
                  }}
                  placeholder="可选：输入目标文风（例：刘慈欣硬科幻，与 SFT 提炼所填一致；留空则由模型原味输出）"
                />
                {params.customStyle.trim() && (
                  <button
                    type="button"
                    className="btn btn--ghost"
                    style={{ height: 30, padding: '0 8px', fontSize: 12 }}
                    onClick={() => {
                      setParams((p) => ({ ...p, styleId: '', customStyle: '' }));
                      updateActiveChapter({ styleId: '', styleLabel: '' });
                    }}
                  >
                    清空
                  </button>
                )}
              </div>
            )}

            {advancedOpen && (
              <div className="advanced-panel">
                <div className="slider-item">
                  <div className="slider-head">
                    <span>Temperature</span>
                    <span className="mono">{params.temperature.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={1.3}
                    step={0.05}
                    value={params.temperature}
                    onChange={(e) =>
                      setParams((p) => ({ ...p, temperature: parseFloat(e.target.value) }))
                    }
                  />
                </div>
                <div className="slider-item">
                  <div className="slider-head">
                    <span>Top-P</span>
                    <span className="mono">{params.topP.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.5}
                    max={1.0}
                    step={0.02}
                    value={params.topP}
                    onChange={(e) => setParams((p) => ({ ...p, topP: parseFloat(e.target.value) }))}
                  />
                </div>
                <div className="slider-item" title="自适应尾概率截断（推荐 0.05–0.08）：优于固定 Top-K，保留文学用词同时砍掉胡言与循环尾词">
                  <div className="slider-head">
                    <span>Min-P</span>
                    <span className="mono">{params.minP > 0 ? params.minP.toFixed(2) : '关闭'}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={0.25}
                    step={0.01}
                    value={params.minP}
                    onChange={(e) => setParams((p) => ({ ...p, minP: parseFloat(e.target.value) }))}
                  />
                </div>
                <div className="slider-item" title="DRY 指数复读抑制（仅作用于已生成正文，绝不惩罚 Prompt 人名/专名与标点，推荐 0.6–1.0）">
                  <div className="slider-head">
                    <span>DRY 反复读</span>
                    <span className="mono">{params.dryMultiplier > 0 ? params.dryMultiplier.toFixed(2) : '关闭'}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={2.0}
                    step={0.1}
                    value={params.dryMultiplier}
                    onChange={(e) =>
                      setParams((p) => ({ ...p, dryMultiplier: parseFloat(e.target.value) }))
                    }
                  />
                </div>
                <div className="slider-item" title="启用 Min-P 时建议 Top-K 设为 0（关闭）">
                  <div className="slider-head">
                    <span>Top-K</span>
                    <span className="mono">{params.topK > 0 ? params.topK : '关闭'}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    step={5}
                    value={params.topK}
                    onChange={(e) => setParams((p) => ({ ...p, topK: parseInt(e.target.value, 10) }))}
                  />
                </div>
                <div className="slider-item" title="仅作用于生成正文；已启用 DRY 时建议保持 1.00">
                  <div className="slider-head">
                    <span>Repetition Penalty</span>
                    <span className="mono">{params.repetitionPenalty.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={1.0}
                    max={1.25}
                    step={0.01}
                    value={params.repetitionPenalty}
                    onChange={(e) =>
                      setParams((p) => ({
                        ...p,
                        repetitionPenalty: parseFloat(e.target.value),
                      }))
                    }
                  />
                </div>
                <div
                  className="slider-item"
                  title="轻度存在惩罚（推荐 0.10–0.25，已自动豁免标点/换行与中文常用虚词，vLLM 不再叠加全局 frequency_penalty）"
                >
                  <div className="slider-head">
                    <span>Presence Penalty</span>
                    <span className="mono">{params.presencePenalty.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1.0}
                    step={0.05}
                    value={params.presencePenalty}
                    onChange={(e) =>
                      setParams((p) => ({
                        ...p,
                        presencePenalty: parseFloat(e.target.value),
                      }))
                    }
                  />
                </div>
                <div
                  className={`slider-item ${currentModelDisplay.kind !== 'lora' ? 'is-disabled' : ''}`}
                  title="实时缩放 LoRA 适配器注入强度（推荐 0.45–0.65，保留文风同时保持底座逻辑与分段能力）"
                >
                  <div className="slider-head">
                    <span>LoRA 风格强度</span>
                    <span className="mono">
                      {currentModelDisplay.kind === 'lora'
                        ? params.loraScale <= 0.01
                          ? '0.00（对照底座）'
                          : params.loraScale.toFixed(2)
                        : '仅 LoRA'}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1.2}
                    step={0.05}
                    disabled={currentModelDisplay.kind !== 'lora'}
                    value={params.loraScale}
                    onChange={(e) =>
                      setParams((p) => ({
                        ...p,
                        loraScale: parseFloat(e.target.value),
                      }))
                    }
                  />
                </div>
              </div>
            )}

            <div className="composer-footer">
              <div className="composer-chips">
                <button
                  type="button"
                  className={`chip ${styleInputOpen || currentStyleLabel ? 'is-on' : ''}`}
                  onClick={() => setStyleInputOpen((v) => !v)}
                  aria-expanded={styleInputOpen}
                  title="可选自定义目标文风；留空则不注入任何文风指令，原味释放微调模型"
                >
                  <span>
                    {currentStyleLabel
                      ? `文风 · ${currentStyleLabel.slice(0, 12)}${currentStyleLabel.length > 12 ? '…' : ''}`
                      : '文风（留空）'}
                  </span>
                </button>

                <div className="popover-anchor" ref={lengthMenuRef}>
                  <button
                    type="button"
                    className={`chip ${lengthMenuOpen ? 'is-on' : ''}`}
                    onClick={() => setLengthMenuOpen((v) => !v)}
                    aria-expanded={lengthMenuOpen}
                  >
                    <span className="tabular">{params.targetWords} 字</span>
                    <CaretDown size={11} />
                  </button>
                  {lengthMenuOpen && (
                    <div
                      className="popover popover--up popover--narrow"
                      role="listbox"
                      aria-label="目标字数"
                    >
                      <div className="popover-list">
                        {TARGET_WORD_OPTIONS.map((w) => (
                          <button
                            key={w}
                            type="button"
                            role="option"
                            aria-selected={params.targetWords === w}
                            className={`option-row ${params.targetWords === w ? 'is-selected' : ''}`}
                            onClick={() => {
                              setParams((p) => ({ ...p, targetWords: w }));
                              setLengthMenuOpen(false);
                            }}
                          >
                            <div className="option-top">
                              <span className="tabular">
                                {w} 字{params.autoExpand && w >= 2500 ? `（${recommendBeatCount(w)} 幕）` : ''}
                              </span>
                              {params.targetWords === w && <Check size={13} />}
                            </div>
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                {currentModelDisplay.kind !== 'base' && (
                  <button
                    type="button"
                    className={`chip ${params.twoStageStyleRewrite && editorBrain?.ready ? 'is-on' : ''}`}
                    onClick={() => {
                      if (!editorBrain?.ready) {
                        showToast('请先在「节点与权限」配置强模型编辑脑 API（如 DeepSeek）即可开启方案 A 两阶段写作');
                        return;
                      }
                      setParams((p) => ({ ...p, twoStageStyleRewrite: !p.twoStageStyleRewrite }));
                    }}
                    aria-pressed={Boolean(params.twoStageStyleRewrite && editorBrain?.ready)}
                    title={
                      editorBrain?.ready
                        ? `方案 A 两阶段写作：先由 ${editorBrain.model} 依据四层记忆写逻辑初稿，再由微调模型逐段做同构文风改写（防复读、保逻辑）`
                        : '需先在「节点与权限」配置强模型编辑脑 API（DeepSeek）'
                    }
                  >
                    <MagicWand size={13} />
                    <span>方案A 两阶段</span>
                  </button>
                )}

                {params.targetWords >= 2500 && !(params.twoStageStyleRewrite && currentModelDisplay.kind !== 'base' && editorBrain?.ready) && (
                  <button
                    type="button"
                    className={`chip ${params.autoExpand ? 'is-on' : ''}`}
                    onClick={() => setParams((p) => ({ ...p, autoExpand: !p.autoExpand }))}
                    aria-pressed={params.autoExpand}
                    title={`目标 ≥ 2500 字时，自动拆分为 ${recommendBeatCount(params.targetWords)} 个连续场次由模型逐幕无缝接写`}
                  >
                    <Sparkle size={13} />
                    <span>分幕达标</span>
                  </button>
                )}

                <button
                  type="button"
                  className={`chip ${params.enableThinking ? 'is-on' : ''}`}
                  onClick={() => setParams((p) => ({ ...p, enableThinking: !p.enableThinking }))}
                  aria-pressed={params.enableThinking}
                >
                  <Brain size={13} />
                  <span>思考模式</span>
                </button>

                <button
                  type="button"
                  className={`chip ${advancedOpen ? 'is-on' : ''}`}
                  onClick={() => setAdvancedOpen((v) => !v)}
                  aria-expanded={advancedOpen}
                  title="采样高级参数"
                >
                  <SlidersHorizontal size={13} />
                  <span className="desktop-text">采样</span>
                </button>
              </div>

              <div className="composer-actions">
                {isStreaming ? (
                  <button
                    type="button"
                    className="stop-btn"
                    onClick={() => abortRef.current?.abort()}
                  >
                    <Stop size={13} weight="fill" />
                    <span>停止</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    className="send-btn"
                    onClick={() => handleGenerate(primaryMode)}
                  >
                    <span>{hasDraft ? (isShortStory ? '继续往下写' : '续写下一场') : isShortStory ? '生成短篇' : '生成'}</span>
                    <ArrowUp size={14} weight="bold" />
                  </button>
                )}
              </div>
            </div>
          </div>
        </section>
      </main>

      {/* Right Slide-Over Inspector Drawer */}
      {inspectorOpen && (
        <>
          <div
            className="inspector-backdrop"
            onClick={() => setInspectorOpen(false)}
            aria-hidden="true"
          />
          <aside className="inspector-drawer" aria-label="版本记录与记忆命中">
            <div className="drawer-header">
              <h2 className="drawer-title">版本与记忆运行信息</h2>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setInspectorOpen(false)}
                aria-label="关闭抽屉"
              >
                <X size={15} />
              </button>
            </div>

            <div className="side-section">
              <span className="side-title">当前生成状态</span>
              <div className="stat-list">
                <div className="stat-row">
                  <span className="stat-key">选用权重</span>
                  <span className="stat-val">{activeChapter.modelLabel || currentModelDisplay.label}</span>
                </div>
                <div className="stat-row">
                  <span className="stat-key">所属底座</span>
                  <span className="stat-val mono">{currentModelDisplay.baseModel}</span>
                </div>
                <div className="stat-row">
                  <span className="stat-key">推理节点</span>
                  <span className="stat-val mono">
                    {modelsData?.activeWorker
                      ? `${modelsData.activeWorker.gpuName} (${modelsData.activeWorker.engine || 'transformers'})`
                      : '离线 / 训练占用'}
                  </span>
                </div>
                <div className="stat-row">
                  <span className="stat-key">本章字数</span>
                  <span className="stat-val tabular">{charCount} 字</span>
                </div>
                <div className="stat-row">
                  <span className="stat-key">生成速率</span>
                  <span className="stat-val mono">
                    {activeChapter.tokensPerSec ? `${activeChapter.tokensPerSec} tok/s` : '—'}
                  </span>
                </div>
              </div>
            </div>

            <div className="side-section">
              <div className="field-label-row">
                <span className="side-title">5 万字记忆与上下文编译器</span>
                <button
                  type="button"
                  className="link-btn"
                  disabled={reindexingMemory}
                  onClick={handleReindexNovelMemory}
                >
                  {reindexingMemory ? '建库中…' : '重建索引'}
                </button>
              </div>
              <label className="bible-toggle" style={{ padding: '4px 2px' }}>
                <span>自动衔接上章末尾片段</span>
                <input
                  type="checkbox"
                  checked={params.includePrevEnding}
                  onChange={(e) =>
                    setParams((p) => ({ ...p, includePrevEnding: e.target.checked }))
                  }
                />
              </label>
              <label className="bible-toggle" style={{ padding: '4px 2px' }}>
                <span>L3 跨章混合检索（BM25 / 语义向量）</span>
                <input
                  type="checkbox"
                  checked={params.enableMemoryRetrieval}
                  onChange={(e) =>
                    setParams((p) => ({ ...p, enableMemoryRetrieval: e.target.checked }))
                  }
                />
              </label>
              <div className="slider-item" style={{ marginTop: 6 }}>
                <div className="slider-head">
                  <span>单场记忆注入预算上限</span>
                  <span className="mono">{params.memoryBudgetChars} 字</span>
                </div>
                <input
                  type="range"
                  min={1200}
                  max={4000}
                  step={200}
                  value={params.memoryBudgetChars}
                  onChange={(e) =>
                    setParams((p) => ({ ...p, memoryBudgetChars: parseInt(e.target.value, 10) }))
                  }
                />
              </div>
              <div className="stat-list" style={{ marginTop: 8 }}>
                <div className="stat-row">
                  <span className="stat-key">L0 硬公理 / L1 卷幕</span>
                  <span className="stat-val mono">
                    {(novel.canonRules || []).length} 条 / {(novel.arcs || []).length} 幕
                  </span>
                </div>
                <div className="stat-row">
                  <span className="stat-key">L2 信息差 / 时间线</span>
                  <span className="stat-val mono">
                    {(novel.epistemicFacts || []).length} 条 / {(novel.timelineEvents || []).length} 条
                  </span>
                </div>
                <div className="stat-row">
                  <span className="stat-key">L3 历史分块索引</span>
                  <span className="stat-val mono">
                    {novel.chunkStats?.totalChunks || 0} 块（{novel.chunkStats?.embeddedChunks || 0} 向量）
                  </span>
                </div>
              </div>
            </div>

            {compiledContext && (
              <div className="side-section">
                <span className="side-title">
                  最近一次上下文编译清单（{compiledContext.manifest.totalChars} / {compiledContext.manifest.budgetChars} 字）
                </span>
                <div className="subpanel form-stack" style={{ gap: 5 }}>
                  <div className="field-hint" style={{ margin: 0 }}>
                    检索引擎：
                    <strong className="mono">
                      {compiledContext.manifest.retrievalMode === 'hybrid_vector_bm25'
                        ? '语义向量 + BM25'
                        : compiledContext.manifest.retrievalMode === 'bm25_entity'
                          ? 'BM25 + 实体加权'
                          : '无历史块/未启用'}
                    </strong>
                  </div>
                  {compiledContext.activeCharacters.length > 0 && (
                    <div className="field-hint" style={{ margin: 0 }}>
                      本场注入角色：{compiledContext.activeCharacters.join('、')}
                    </div>
                  )}
                  {compiledContext.prunedCharacters.length > 0 && (
                    <div className="field-hint" style={{ margin: 0, color: 'var(--text-muted)' }}>
                      已裁剪未出场角色：{compiledContext.prunedCharacters.join('、')}
                    </div>
                  )}
                  {compiledContext.manifest.layers.map((layer) => (
                    <div key={layer.id} className="stat-row" style={{ fontSize: 11.5 }}>
                      <span className="stat-key">{layer.label}</span>
                      <span className="stat-val mono">{layer.chars} 字</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {lastRetrieved.length > 0 && (
              <div className="side-section">
                <span className="side-title">最近一次召回的历史片段（{lastRetrieved.length}）</span>
                <div className="form-stack">
                  {lastRetrieved.map((s, idx) => (
                    <div key={idx} className="subpanel">
                      <div className="field-label-row" style={{ marginBottom: 4 }}>
                        <strong style={{ fontSize: 12 }}>第{s.chapterNumber}章 {s.chapterTitle}</strong>
                        <span className="panel-meta">{s.matchedTerms.join(' · ')}</span>
                      </div>
                      <p className="field-hint">{s.text.slice(0, 160)}…</p>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="side-section">
              <span className="side-title">
                历史版本快照（{activeChapter.snapshots?.length || 0}）
              </span>
              {!activeChapter.snapshots || activeChapter.snapshots.length === 0 ? (
                <p style={{ fontSize: 12.5, color: 'var(--text-muted)', margin: 0 }}>
                  当你切换不同底座或微调权重重写本章时，旧稿会自动保存在这里，方便随时对比回退。
                </p>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {activeChapter.snapshots.map((snap) => (
                    <button
                      key={snap.id}
                      type="button"
                      className="snapshot-card"
                      onClick={() => handleRestoreSnapshot(snap)}
                    >
                      <div className="snapshot-top">
                        <span>{snap.modelLabel}</span>
                        <span className="mono">{formatTime(snap.createdAt)}</span>
                      </div>
                      <span className="snapshot-sub">
                        {snap.styleLabel ? `${snap.styleLabel} · ` : ''}{snap.charCount} 字
                        {snap.tokensPerSec ? ` · ${snap.tokensPerSec} tok/s` : ''}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </aside>
        </>
      )}
    </div>
  );
};
