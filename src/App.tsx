import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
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
  FadersHorizontal,
  Moon,
  Plus,
  SidebarSimple,
  SlidersHorizontal,
  Sparkle,
  Stop,
  Sun,
  Trash,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import {
  STYLE_PRESETS,
  TARGET_WORD_OPTIONS,
  RESERVED_LORA_SLOTS,
  SAMPLE_PROMPTS,
  DEFAULT_STORY_BIBLE,
  createInitialChapter,
} from './data/presets';
import { streamNovelCompletion } from './lib/stream';
import type {
  Chapter,
  DraftSnapshot,
  HealthResponse,
  ModelOption,
  SamplePrompt,
  StoryBible,
  ThemeMode,
  WritingParams,
} from './types';

const STORAGE_KEY_BIBLE = 'bragi_story_bible_v1';
const STORAGE_KEY_CHAPTERS = 'bragi_chapters_v1';
const STORAGE_KEY_THEME = 'bragi_theme_v1';
const STORAGE_KEY_CUSTOM_LORA = 'bragi_custom_lora_ids_v1';

function countProseChars(text: string): number {
  return text.replace(/\s+/g, '').length;
}

function loadJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function formatTime(ts: number): string {
  const d = new Date(ts);
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

export default function App() {
  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = localStorage.getItem(STORAGE_KEY_THEME);
    if (saved === 'dark' || saved === 'light') return saved;
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  });

  const [bible, setBible] = useState<StoryBible>(() =>
    loadJson<StoryBible>(STORAGE_KEY_BIBLE, DEFAULT_STORY_BIBLE)
  );

  const [chapters, setChapters] = useState<Chapter[]>(() => {
    const loaded = loadJson<Chapter[]>(STORAGE_KEY_CHAPTERS, []);
    return loaded.length > 0 ? loaded : [createInitialChapter(1)];
  });

  const [activeChapterId, setActiveChapterId] = useState<string>(() => chapters[0]?.id || '');

  const [customLoraIds, setCustomLoraIds] = useState<string[]>(() =>
    loadJson<string[]>(STORAGE_KEY_CUSTOM_LORA, [])
  );
  const [newLoraInput, setNewLoraInput] = useState('');

  const [selectedModelId, setSelectedModelId] = useState<string>('Qwen/Qwen3-8B');
  const [params, setParams] = useState<WritingParams>({
    styleId: 'minimal-cold',
    customStyle: '',
    targetWords: 1000,
    enableThinking: true,
    temperature: 0.8,
    topP: 0.9,
    repetitionPenalty: 1.05,
    includePrevEnding: true,
  });

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [checkingHealth, setCheckingHealth] = useState(false);

  const [isStreaming, setIsStreaming] = useState(false);
  const [isSummarizing, setIsSummarizing] = useState(false);
  const [liveTokens, setLiveTokens] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [bibleExpanded, setBibleExpanded] = useState(false);
  const [thinkingOpen, setThinkingOpen] = useState(true);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [connMenuOpen, setConnMenuOpen] = useState(false);
  const [styleMenuOpen, setStyleMenuOpen] = useState(false);
  const [lengthMenuOpen, setLengthMenuOpen] = useState(false);

  const [apiBaseInput, setApiBaseInput] = useState('http://127.0.0.1:18000/v1');
  const [toast, setToast] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const readerScrollRef = useRef<HTMLDivElement | null>(null);
  const modelMenuRef = useRef<HTMLDivElement | null>(null);
  const connMenuRef = useRef<HTMLDivElement | null>(null);
  const styleMenuRef = useRef<HTMLDivElement | null>(null);
  const lengthMenuRef = useRef<HTMLDivElement | null>(null);
  const promptRef = useRef<HTMLTextAreaElement | null>(null);

  const activeChapter = useMemo(
    () => chapters.find((c) => c.id === activeChapterId) || chapters[0],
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

  const showToast = useCallback((msg: string) => setToast(msg), []);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 3000);
    return () => clearTimeout(t);
  }, [toast]);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(STORAGE_KEY_THEME, theme);
  }, [theme]);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY_BIBLE, JSON.stringify(bible));
  }, [bible]);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY_CHAPTERS, JSON.stringify(chapters));
  }, [chapters]);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY_CUSTOM_LORA, JSON.stringify(customLoraIds));
  }, [customLoraIds]);

  useEffect(() => {
    const onMouseDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (modelMenuOpen && modelMenuRef.current && !modelMenuRef.current.contains(target)) {
        setModelMenuOpen(false);
      }
      if (connMenuOpen && connMenuRef.current && !connMenuRef.current.contains(target)) {
        setConnMenuOpen(false);
      }
      if (styleMenuOpen && styleMenuRef.current && !styleMenuRef.current.contains(target)) {
        setStyleMenuOpen(false);
      }
      if (lengthMenuOpen && lengthMenuRef.current && !lengthMenuRef.current.contains(target)) {
        setLengthMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setModelMenuOpen(false);
        setConnMenuOpen(false);
        setStyleMenuOpen(false);
        setLengthMenuOpen(false);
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
  }, [modelMenuOpen, connMenuOpen, styleMenuOpen, lengthMenuOpen]);

  const checkHealth = useCallback(
    async (quiet = false) => {
      if (!quiet) setCheckingHealth(true);
      try {
        const res = await fetch('/api/health');
        const data = (await res.json()) as HealthResponse;
        setHealth(data);
        if (data.apiBaseUrl) setApiBaseInput(data.apiBaseUrl);
        if (data.connected && data.models.length > 0) {
          setSelectedModelId((curr) => {
            const exists =
              data.models.some((m) => m.id === curr) ||
              RESERVED_LORA_SLOTS.some((r) => r.id === curr) ||
              customLoraIds.includes(curr);
            return exists ? curr : data.models[0].id;
          });
        }
      } catch {
        setHealth({
          connected: false,
          latencyMs: 0,
          apiBaseUrl: apiBaseInput,
          models: [],
          colab: { session: null, hardware: null, endpoint: null, statusText: null },
          error: '无法连接本地 Bragi 代理服务',
        });
      } finally {
        if (!quiet) setCheckingHealth(false);
      }
    },
    [apiBaseInput, customLoraIds]
  );

  useEffect(() => {
    checkHealth();
    const timer = setInterval(() => checkHealth(true), 25_000);
    return () => clearInterval(timer);
  }, [checkHealth]);

  const modelOptions = useMemo<ModelOption[]>(() => {
    const liveIds = new Set((health?.models || []).map((m) => m.id));
    const list: ModelOption[] = [];

    if (health?.models && health.models.length > 0) {
      for (const m of health.models) {
        const isLora = Boolean(m.parent) || /lora/i.test(m.id);
        const isBaseQwen = m.id === 'Qwen/Qwen3-8B';
        list.push({
          id: m.id,
          displayName: isBaseQwen ? 'Bragi · 原典' : isLora ? `Bragi · ${m.id}` : m.id,
          badge: isLora ? 'LoRA' : 'Base',
          description: isBaseQwen
            ? '原版 Qwen3-8B 基座模型，支持直出与思考双模式。'
            : isLora
              ? `已挂载的 LoRA 适配器（基于 ${m.parent || 'Qwen3-8B'}）。`
              : '远端已加载模型。',
          kind: isLora ? 'lora' : 'base',
          status: 'online',
          maxModelLen: m.maxModelLen,
        });
      }
    } else {
      list.push({
        id: 'Qwen/Qwen3-8B',
        displayName: 'Bragi · 原典',
        badge: 'Base',
        description: '原版 Qwen/Qwen3-8B 基座模型（等待 Colab 连通）。',
        kind: 'base',
        status: 'offline',
      });
    }

    for (const slot of RESERVED_LORA_SLOTS) {
      if (!liveIds.has(slot.id)) {
        list.push({
          id: slot.id,
          displayName: slot.displayName,
          badge: 'LoRA 预留',
          description: slot.description,
          kind: 'lora',
          status: 'reserved',
        });
      }
    }

    for (const cid of customLoraIds) {
      if (!liveIds.has(cid) && !RESERVED_LORA_SLOTS.some((r) => r.id === cid)) {
        list.push({
          id: cid,
          displayName: `自定义 · ${cid}`,
          badge: 'LoRA',
          description: '自定义 LoRA 槽位，挂载后即可切换使用。',
          kind: 'lora',
          status: 'reserved',
        });
      }
    }

    return list;
  }, [health, customLoraIds]);

  const currentModel = useMemo(
    () => modelOptions.find((m) => m.id === selectedModelId) || modelOptions[0],
    [modelOptions, selectedModelId]
  );

  const updateActiveChapter = useCallback(
    (patch: Partial<Chapter>) => {
      setChapters((prev) =>
        prev.map((ch) =>
          ch.id === activeChapter.id ? { ...ch, ...patch, updatedAt: Date.now() } : ch
        )
      );
    },
    [activeChapter.id]
  );

  const handleAddChapter = () => {
    const nextNum = chapters.length + 1;
    const created = createInitialChapter(nextNum);
    created.modelId = currentModel.id;
    created.modelLabel = currentModel.displayName;
    setChapters((prev) => [...prev, created]);
    setActiveChapterId(created.id);
    setMobileSidebarOpen(false);
    showToast(`已新建第 ${nextNum} 章`);
  };

  const handleDeleteChapter = (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    if (chapters.length <= 1) {
      showToast('至少保留一个章节');
      return;
    }
    const target = chapters.find((c) => c.id === id);
    if (target && target.content.trim() && !window.confirm(`确定删除「${target.title}」吗？`)) {
      return;
    }
    const remaining = chapters
      .filter((c) => c.id !== id)
      .map((c, idx) => ({ ...c, number: idx + 1 }));
    setChapters(remaining);
    if (activeChapterId === id) {
      setActiveChapterId(remaining[Math.max(0, remaining.length - 1)].id);
    }
  };

  const handleApplySample = (sample: SamplePrompt) => {
    setBible((prev) => ({
      ...prev,
      bookTitle: prev.bookTitle === '未命名长篇' ? sample.chapterTitle : prev.bookTitle,
      worldSetting: sample.worldSetting,
      characters: sample.characters,
      recap: sample.recap,
    }));
    setParams((prev) => ({ ...prev, styleId: sample.styleId }));
    updateActiveChapter({
      title: `第${activeChapter.number}章　${sample.chapterTitle}`,
      prompt: sample.prompt,
    });
    promptRef.current?.focus();
    showToast(`已载入「${sample.chapterTitle}」设定与细纲`);
  };

  const buildMessages = (
    userPrompt: string,
    mode: 'write' | 'continue'
  ): Array<{ role: 'system' | 'user' | 'assistant'; content: string }> => {
    const preset = STYLE_PRESETS.find((s) => s.id === params.styleId);
    const styleGuide =
      params.styleId === 'custom'
        ? params.customStyle.trim()
          ? `文风要求：${params.customStyle.trim()}`
          : ''
        : preset?.instruction || '';

    const systemParts = [
      '你是布拉吉（Bragi），一位极具文学自觉与长篇叙事掌控力的中文小说作家。',
      '写作准则：直接输出高质量小说正文，不要写开场白或结尾总结，不要用 Markdown 标题或列表符号，以自然段落呈现。',
      styleGuide,
      `字数目标：本次输出约 ${params.targetWords} 中文字符，保持场景完整与自然收束。`,
    ].filter(Boolean);

    if (bible.injectIntoPrompt) {
      const loreBlocks: string[] = [];
      if (bible.bookTitle.trim() && bible.bookTitle !== '未命名长篇') {
        loreBlocks.push(`【作品名】${bible.bookTitle.trim()}`);
      }
      if (bible.worldSetting.trim()) {
        loreBlocks.push(`【世界观与基调】\n${bible.worldSetting.trim()}`);
      }
      if (bible.characters.trim()) {
        loreBlocks.push(`【核心人物设定】\n${bible.characters.trim()}`);
      }
      if (bible.recap.trim()) {
        loreBlocks.push(`【前情提要】\n${bible.recap.trim()}`);
      }
      if (loreBlocks.length > 0) {
        systemParts.push(`\n请遵循以下长篇连续设定：\n${loreBlocks.join('\n\n')}`);
      }
    }

    const messages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }> = [
      { role: 'system', content: systemParts.join('\n') },
    ];

    if (mode === 'continue' && activeChapter.content.trim()) {
      const tail = activeChapter.content.trim().slice(-1800);
      messages.push({
        role: 'user',
        content: `当前章节「${activeChapter.title}」已写正文末尾：\n\n${tail}\n\n请无缝顺接继续往下写${
          userPrompt.trim() ? `，后续剧情要求：${userPrompt.trim()}` : '，自然推进冲突与细节。'
        }\n注意：直接从下一句或下一段续写，不要重复已写句子。`,
      });
    } else {
      const prevTail =
        params.includePrevEnding && prevChapter?.content.trim()
          ? `\n\n【上一章末尾衔接片段】\n${prevChapter.content.trim().slice(-700)}`
          : '';
      messages.push({
        role: 'user',
        content: `章节标题：${activeChapter.title}${prevTail}\n\n【本章剧情细纲与指令】\n${userPrompt.trim()}`,
      });
    }

    return messages;
  };

  const handleGenerate = async (mode: 'write' | 'continue' = 'write') => {
    if (isStreaming) return;

    const promptText = activeChapter.prompt.trim();
    if (mode === 'write' && !promptText) {
      setErrorMsg('请先输入本章剧情细纲或写作指令，或点击上方示例开篇试写。');
      promptRef.current?.focus();
      return;
    }

    if (currentModel.status === 'reserved') {
      setErrorMsg(
        `「${currentModel.displayName}」尚未挂载权重。请先切换为在线的「Bragi · 原典」，或在微调完成后通过 --lora 挂载。`
      );
      return;
    }

    setErrorMsg(null);
    setIsStreaming(true);
    setLiveTokens(0);

    const baseContent =
      mode === 'continue' && activeChapter.content.trim()
        ? `${activeChapter.content.trimEnd()}\n\n`
        : '';
    const prevContent = activeChapter.content;
    const prevThinking = activeChapter.thinking;

    let nextSnapshots = activeChapter.snapshots;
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
      nextSnapshots = [snap, ...activeChapter.snapshots].slice(0, 8);
    }

    const activeStyleLabel =
      params.styleId === 'custom'
        ? params.customStyle.trim() || '自定义文风'
        : STYLE_PRESETS.find((s) => s.id === params.styleId)?.label || '白描冷峻';

    updateActiveChapter({
      content: baseContent,
      thinking: '',
      modelId: currentModel.id,
      modelLabel: currentModel.displayName,
      styleId: params.styleId,
      styleLabel: activeStyleLabel,
      targetWords: params.targetWords,
      thinkingEnabled: params.enableThinking,
      tokensPerSec: null,
      durationSec: null,
      snapshots: nextSnapshots,
    });

    const controller = new AbortController();
    abortRef.current = controller;

    const estimatedMaxTokens = Math.min(
      6144,
      Math.round(params.targetWords * 1.45) + (params.enableThinking ? 1400 : 300)
    );

    try {
      const result = await streamNovelCompletion({
        model: currentModel.id,
        messages: buildMessages(promptText, mode),
        temperature: params.temperature,
        topP: params.topP,
        repetitionPenalty: params.repetitionPenalty,
        maxTokens: estimatedMaxTokens,
        enableThinking: params.enableThinking,
        signal: controller.signal,
        onDelta: ({ content, thinking, tokenCount }) => {
          setLiveTokens(tokenCount);
          setChapters((prev) =>
            prev.map((ch) =>
              ch.id === activeChapter.id
                ? { ...ch, content: baseContent + content, thinking, updatedAt: Date.now() }
                : ch
            )
          );
          if (readerScrollRef.current) {
            const el = readerScrollRef.current;
            if (el.scrollHeight - el.scrollTop - el.clientHeight < 140) {
              el.scrollTop = el.scrollHeight;
            }
          }
        },
      });

      setChapters((prev) =>
        prev.map((ch) =>
          ch.id === activeChapter.id
            ? {
                ...ch,
                content: baseContent + result.content,
                thinking: result.thinking,
                tokensPerSec: result.tokensPerSec,
                durationSec: result.durationSec,
                updatedAt: Date.now(),
              }
            : ch
        )
      );
    } catch (err: any) {
      if (err?.name === 'AbortError') {
        showToast('已停止生成，已输出内容已保留');
      } else {
        setErrorMsg(err?.message || '生成失败，请检查 Colab GPU 推理服务与隧道连接。');
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
    }
  };

  const handleStop = () => abortRef.current?.abort();

  const handleSummarizeToRecap = async () => {
    if (!activeChapter.content.trim() || isStreaming || isSummarizing) return;
    if (currentModel.status === 'reserved') {
      showToast('请先切换到在线模型再提炼前情');
      return;
    }
    setIsSummarizing(true);
    const controller = new AbortController();
    try {
      const res = await streamNovelCompletion({
        model: currentModel.id,
        messages: [
          {
            role: 'system',
            content:
              '你是小说编辑。请将以下章节浓缩为 120～180 字的紧凑「前情提要」，保留关键剧情推进与悬念，直接输出提要文本。',
          },
          {
            role: 'user',
            content: `章节：${activeChapter.title}\n\n${activeChapter.content.slice(0, 5000)}`,
          },
        ],
        temperature: 0.3,
        topP: 0.85,
        repetitionPenalty: 1.0,
        maxTokens: 400,
        enableThinking: false,
        signal: controller.signal,
        onDelta: () => {},
      });
      if (res.content.trim()) {
        setBible((prev) => ({
          ...prev,
          recap: prev.recap.trim()
            ? `${prev.recap.trim()}\n\n[${activeChapter.title}] ${res.content.trim()}`
            : `[${activeChapter.title}] ${res.content.trim()}`,
        }));
        showToast('已提炼本章摘要至前情提要');
      }
    } catch (err: any) {
      showToast(`提炼失败：${err?.message || '连接异常'}`);
    } finally {
      setIsSummarizing(false);
    }
  };

  const handleRestoreSnapshot = (snap: DraftSnapshot) => {
    if (isStreaming) return;
    updateActiveChapter({
      content: snap.content,
      thinking: snap.thinking,
      modelId: snap.modelId,
      modelLabel: snap.modelLabel,
      styleLabel: snap.styleLabel,
      tokensPerSec: snap.tokensPerSec,
      durationSec: snap.durationSec,
    });
    setInspectorOpen(false);
    showToast(`已切换审阅「${snap.modelLabel}」${formatTime(snap.createdAt)} 版本`);
  };

  const handleCopyProse = async () => {
    if (!activeChapter.content.trim()) return;
    try {
      await navigator.clipboard.writeText(`${activeChapter.title}\n\n${activeChapter.content}`);
      setCopied(true);
      showToast('已复制本章正文');
      setTimeout(() => setCopied(false), 1800);
    } catch {
      showToast('复制失败，请手动复制');
    }
  };

  const handleExportMarkdown = () => {
    const md = [
      `# ${bible.bookTitle}`,
      '',
      ...chapters.flatMap((c) => [`## ${c.title}`, '', c.content.trim() || '（待撰写）', '']),
    ].join('\n');
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${bible.bookTitle || 'bragi-novel'}.md`;
    a.click();
    URL.revokeObjectURL(url);
    showToast('已导出 Markdown 全书稿件');
  };

  const handleSaveApiBase = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const res = await fetch('/api/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ apiBaseUrl: apiBaseInput }),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.error || '保存失败');
        return;
      }
      showToast('已更新 API 地址，正在重测');
      checkHealth();
    } catch {
      showToast('无法写入配置');
    }
  };

  const handleAddCustomLora = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = newLoraInput.trim();
    if (!cleaned) return;
    if (!customLoraIds.includes(cleaned)) {
      setCustomLoraIds((prev) => [...prev, cleaned]);
    }
    setSelectedModelId(cleaned);
    setNewLoraInput('');
    setModelMenuOpen(false);
    showToast(`已添加 LoRA 槽位：${cleaned}`);
  };

  const charCount = countProseChars(activeChapter.content);
  const paragraphs = activeChapter.content
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);
  const hasDraft = paragraphs.length > 0;
  const primaryMode: 'write' | 'continue' = hasDraft ? 'continue' : 'write';
  const hasAnyLore = Boolean(
    bible.worldSetting.trim() || bible.characters.trim() || bible.recap.trim()
  );
  const currentStyleLabel =
    STYLE_PRESETS.find((s) => s.id === params.styleId)?.label || '白描冷峻';

  return (
    <div className={`app-shell ${sidebarCollapsed ? 'is-sidebar-collapsed' : ''}`}>
      {/* Mobile Sidebar Backdrop */}
      {mobileSidebarOpen && (
        <div
          className="inspector-backdrop"
          onClick={() => setMobileSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Left Clean Sidebar */}
      <aside className={`sidebar ${mobileSidebarOpen ? 'is-mobile-open' : ''}`} aria-label="章节与故事设定">
        <div className="sidebar-top">
          <div className="brand">
            <span className="brand-name">Bragi</span>
            <span className="brand-sub">布拉吉</span>
          </div>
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
            <SidebarSimple size={16} />
          </button>
        </div>

        <div className="sidebar-scroll">
          {/* Book Title & Chapters */}
          <div className="side-section">
            <label className="sr-only" htmlFor="book-title">
              作品名称
            </label>
            <input
              id="book-title"
              className="book-input"
              value={bible.bookTitle}
              onChange={(e) => setBible((prev) => ({ ...prev, bookTitle: e.target.value }))}
              placeholder="输入作品名…"
            />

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
                    onClick={() => {
                      setActiveChapterId(ch.id);
                      setMobileSidebarOpen(false);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        setActiveChapterId(ch.id);
                        setMobileSidebarOpen(false);
                      }
                    }}
                  >
                    <div className="chapter-item-left">
                      <span className="chapter-num">{String(ch.number).padStart(2, '0')}</span>
                      <span className="chapter-label">{ch.title || `第${ch.number}章`}</span>
                    </div>
                    <div className="chapter-item-right">
                      <span className="chapter-words">{words > 0 ? `${words}` : '空'}</span>
                      {chapters.length > 1 && (
                        <button
                          type="button"
                          className="chapter-delete"
                          aria-label={`删除 ${ch.title}`}
                          onClick={(e) => handleDeleteChapter(ch.id, e)}
                        >
                          <Trash size={12} />
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Collapsible Story Bible */}
          <div className="side-section">
            <div className="side-head">
              <h2 className="side-title">故事设定集</h2>
              <button
                type="button"
                className="link-btn"
                onClick={() => setBibleExpanded((v) => !v)}
                aria-expanded={bibleExpanded}
              >
                {bibleExpanded ? '收起' : '编辑'}
              </button>
            </div>

            <div className="bible-card">
              <label className="bible-toggle">
                <span>续写时自动带入设定</span>
                <input
                  type="checkbox"
                  checked={bible.injectIntoPrompt}
                  onChange={(e) =>
                    setBible((prev) => ({ ...prev, injectIntoPrompt: e.target.checked }))
                  }
                />
              </label>

              {bibleExpanded ? (
                <>
                  <div className="field-group">
                    <label className="field-label" htmlFor="world-setting">
                      世界观与基调
                    </label>
                    <textarea
                      id="world-setting"
                      className="minimal-textarea"
                      rows={3}
                      placeholder="时代背景、氛围或核心设定…"
                      value={bible.worldSetting}
                      onChange={(e) =>
                        setBible((prev) => ({ ...prev, worldSetting: e.target.value }))
                      }
                    />
                  </div>
                  <div className="field-group">
                    <label className="field-label" htmlFor="characters">
                      核心人物
                    </label>
                    <textarea
                      id="characters"
                      className="minimal-textarea"
                      rows={3}
                      placeholder="人物性格、关系与特征…"
                      value={bible.characters}
                      onChange={(e) =>
                        setBible((prev) => ({ ...prev, characters: e.target.value }))
                      }
                    />
                  </div>
                  <div className="field-group">
                    <div className="field-label-row">
                      <label className="field-label" htmlFor="recap">
                        前情提要
                      </label>
                      <button
                        type="button"
                        className="link-btn"
                        disabled={!hasDraft || isStreaming || isSummarizing}
                        onClick={handleSummarizeToRecap}
                      >
                        {isSummarizing ? '提炼中…' : '由本章提炼'}
                      </button>
                    </div>
                    <textarea
                      id="recap"
                      className="minimal-textarea"
                      rows={4}
                      placeholder="上章关键剧情与悬念…"
                      value={bible.recap}
                      onChange={(e) => setBible((prev) => ({ ...prev, recap: e.target.value }))}
                    />
                  </div>
                </>
              ) : (
                <div className="bible-preview">
                  {hasAnyLore ? (
                    <>
                      {bible.worldSetting.trim() && (
                        <div className="bible-preview-line">
                          <strong>世界观</strong>
                          {bible.worldSetting.trim()}
                        </div>
                      )}
                      {bible.characters.trim() && (
                        <div className="bible-preview-line">
                          <strong>人物</strong>
                          {bible.characters.trim()}
                        </div>
                      )}
                      {bible.recap.trim() && (
                        <div className="bible-preview-line">
                          <strong>前情</strong>
                          {bible.recap.trim()}
                        </div>
                      )}
                    </>
                  ) : (
                    <span>点击「编辑」填写世界观、人物与前情提要，或直接载入下方示例。</span>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      </aside>

      {/* Main Writing & Reading Stage */}
      <div className="main-stage">
        {/* Clean Minimalist Top Bar */}
        <header className="topbar">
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
              aria-label="打开章节与设定菜单"
            >
              <SidebarSimple size={16} />
            </button>

            {sidebarCollapsed && (
              <span className="brand-name" style={{ marginRight: 4 }}>
                Bragi
              </span>
            )}

            {/* Model Switcher */}
            <div className="popover-anchor" ref={modelMenuRef}>
              <button
                type="button"
                className="model-pill"
                onClick={() => {
                  setModelMenuOpen((v) => !v);
                  setConnMenuOpen(false);
                }}
                aria-expanded={modelMenuOpen}
                aria-haspopup="listbox"
              >
                <span
                  className={`status-dot ${
                    isStreaming
                      ? 'status-dot--streaming'
                      : currentModel.status === 'online'
                        ? 'status-dot--ok'
                        : currentModel.status === 'reserved'
                          ? 'status-dot--warn'
                          : ''
                  }`}
                />
                <span className="model-pill-name">{currentModel.displayName}</span>
                <span className="model-pill-id">{currentModel.id}</span>
                <span className={`model-tag ${currentModel.kind === 'lora' ? 'model-tag--lora' : ''}`}>
                  {currentModel.badge}
                </span>
                <CaretDown size={12} />
              </button>

              {modelMenuOpen && (
                <div className="popover" role="dialog" aria-label="切换模型权重">
                  <div className="popover-head">
                    <span>模型与 LoRA 切换</span>
                    <button
                      type="button"
                      className="link-btn"
                      onClick={() => checkHealth()}
                      disabled={checkingHealth}
                    >
                      <ArrowsClockwise size={12} style={{ verticalAlign: -1, marginRight: 3 }} />
                      刷新
                    </button>
                  </div>
                  <div className="popover-list" role="listbox">
                    {modelOptions.map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        role="option"
                        aria-selected={opt.id === selectedModelId}
                        className={`option-row ${opt.id === selectedModelId ? 'is-selected' : ''}`}
                        onClick={() => {
                          setSelectedModelId(opt.id);
                          setModelMenuOpen(false);
                        }}
                      >
                        <div className="option-top">
                          <span className="option-top-left">
                            <span
                              className={`status-dot ${
                                opt.status === 'online'
                                  ? 'status-dot--ok'
                                  : opt.status === 'reserved'
                                    ? 'status-dot--warn'
                                    : ''
                              }`}
                            />
                            {opt.displayName}
                          </span>
                          <span
                            className={`option-status ${
                              opt.status === 'online'
                                ? 'option-status--ok'
                                : opt.status === 'reserved'
                                  ? 'option-status--warn'
                                  : ''
                            }`}
                          >
                            {opt.status === 'online'
                              ? '在线'
                              : opt.status === 'reserved'
                                ? '预留待挂载'
                                : '未连通'}
                          </span>
                        </div>
                        <span className="option-meta">
                          {opt.id}
                          {opt.maxModelLen ? ` · ctx ${opt.maxModelLen}` : ''}
                        </span>
                        <span className="option-desc">{opt.description}</span>
                      </button>
                    ))}
                  </div>
                  <form className="popover-footer" onSubmit={handleAddCustomLora}>
                    <label className="field-label" htmlFor="custom-lora">
                      登记后续 LoRA 名称
                    </label>
                    <div className="inline-row">
                      <input
                        id="custom-lora"
                        className="minimal-input tabular"
                        placeholder="如 bragi-lora-v2"
                        value={newLoraInput}
                        onChange={(e) => setNewLoraInput(e.target.value)}
                      />
                      <button type="submit" className="btn">
                        添加
                      </button>
                    </div>
                  </form>
                </div>
              )}
            </div>
          </div>

          <div className="topbar-right">
            {/* Live Colab Health Pill */}
            <div className="popover-anchor" ref={connMenuRef}>
              <button
                type="button"
                className="conn-pill"
                onClick={() => {
                  setConnMenuOpen((v) => !v);
                  setModelMenuOpen(false);
                }}
                aria-expanded={connMenuOpen}
                aria-label="Colab 连接状态"
              >
                <span
                  className={`status-dot ${
                    checkingHealth
                      ? 'status-dot--streaming'
                      : health?.connected
                        ? 'status-dot--ok'
                        : health
                          ? 'status-dot--error'
                          : ''
                  }`}
                />
                <span className="conn-short">
                  {checkingHealth
                    ? '探测中'
                    : health?.connected
                      ? health.colab.hardware || '在线'
                      : '离线'}
                </span>
                {health?.connected && (
                  <span className="conn-detail mono">· {health.latencyMs}ms</span>
                )}
              </button>

              {connMenuOpen && (
                <div className="popover popover--right" role="dialog" aria-label="Colab 节点状态">
                  <div className="popover-head">
                    <span>Colab GPU 节点</span>
                    <button type="button" className="link-btn" onClick={() => checkHealth()}>
                      重测
                    </button>
                  </div>
                  <div style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 12 }}>
                    <div className="stat-list">
                      <div className="stat-row">
                        <span className="stat-key">状态</span>
                        <span className="stat-val">{health?.connected ? '已连通' : '离线'}</span>
                      </div>
                      <div className="stat-row">
                        <span className="stat-key">硬件</span>
                        <span className="stat-val tabular">
                          {health?.colab.hardware ? `Colab ${health.colab.hardware}` : '—'}
                        </span>
                      </div>
                      <div className="stat-row">
                        <span className="stat-key">已加载</span>
                        <span className="stat-val tabular">
                          {health?.models.length ? health.models.map((m) => m.id).join(', ') : '无'}
                        </span>
                      </div>
                    </div>

                    {health?.error && (
                      <div className="error-card" style={{ marginBottom: 0 }}>
                        <div>
                          <strong>连接异常</strong>
                          {health.error}
                        </div>
                      </div>
                    )}

                    <form onSubmit={handleSaveApiBase} className="field-group">
                      <label className="field-label" htmlFor="api-base">
                        上游 API 地址
                      </label>
                      <div className="inline-row">
                        <input
                          id="api-base"
                          className="minimal-input tabular"
                          value={apiBaseInput}
                          onChange={(e) => setApiBaseInput(e.target.value)}
                        />
                        <button type="submit" className="btn">
                          保存
                        </button>
                      </div>
                    </form>

                    <div className="field-group">
                      <span className="field-label">后续挂载 LoRA 命令</span>
                      <code className="code-block">
                        {`python3 /content/colab_serve_qwen3.py \\\n  --model Qwen/Qwen3-8B \\\n  --lora bragi-novel-lora=/content/lora`}
                      </code>
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Version History & Telemetry Drawer Toggle */}
            <button
              type="button"
              className={`btn btn--ghost ${inspectorOpen ? 'is-active' : ''}`}
              onClick={() => setInspectorOpen((v) => !v)}
              aria-expanded={inspectorOpen}
              aria-label="版本对照与遥测"
            >
              <ClockCounterClockwise size={15} />
              <span className="desktop-text">版本与信息</span>
              {activeChapter.snapshots.length > 0 && (
                <span className="badge-count">{activeChapter.snapshots.length}</span>
              )}
            </button>

            {/* Focus Mode */}
            <button
              type="button"
              className={`icon-btn desktop-text ${sidebarCollapsed ? 'is-active' : ''}`}
              onClick={() => setSidebarCollapsed((v) => !v)}
              title={sidebarCollapsed ? '显示侧边栏' : '专注写作'}
              aria-label={sidebarCollapsed ? '显示侧边栏' : '专注写作'}
            >
              <BookOpenText size={16} />
            </button>

            {/* Day / Night Toggle */}
            <button
              type="button"
              className="icon-btn"
              onClick={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
              title={theme === 'light' ? '切换深色模式' : '切换浅色模式'}
              aria-label={theme === 'light' ? '切换深色模式' : '切换浅色模式'}
            >
              {theme === 'light' ? <Moon size={16} /> : <Sun size={16} />}
            </button>
          </div>
        </header>

        {/* Clean Spacious Reading Area */}
        <main className="reader-scroll" ref={readerScrollRef}>
          <div className="reader-inner">
            <div className="chapter-top">
              <label className="sr-only" htmlFor="chapter-title">
                章节标题
              </label>
              <input
                id="chapter-title"
                className="chapter-title-input"
                value={activeChapter.title}
                onChange={(e) => updateActiveChapter({ title: e.target.value })}
                placeholder="无标题章节"
              />
              <div className="chapter-meta">
                <span>{activeChapter.modelLabel}</span>
                <span>·</span>
                <span className="tabular">{charCount} 字</span>
              </div>
            </div>

            {errorMsg && (
              <div className="error-card" role="alert">
                <div style={{ display: 'flex', gap: 10 }}>
                  <WarningCircle
                    size={18}
                    style={{ color: 'var(--status-error)', flexShrink: 0, marginTop: 2 }}
                  />
                  <div>
                    <strong>无法完成生成</strong>
                    {errorMsg}
                  </div>
                </div>
                <button
                  type="button"
                  className="icon-btn"
                  style={{ width: 24, height: 24 }}
                  onClick={() => setErrorMsg(null)}
                  aria-label="关闭提示"
                >
                  <X size={14} />
                </button>
              </div>
            )}

            {/* Inline Collapsible Qwen3 Thinking Trace (shown only when present) */}
            {activeChapter.thinking && (
              <div className="think-card">
                <button
                  type="button"
                  className="think-trigger"
                  onClick={() => setThinkingOpen((v) => !v)}
                  aria-expanded={thinkingOpen}
                >
                  <span className="think-trigger-left">
                    <Brain size={15} />
                    <span>
                      思考过程
                      {isStreaming && !hasDraft ? '（正在推演剧情…）' : `（${countProseChars(activeChapter.thinking)} 字）`}
                    </span>
                  </span>
                  {thinkingOpen ? <CaretDown size={13} /> : <CaretRight size={13} />}
                </button>
                {thinkingOpen && <div className="think-body">{activeChapter.thinking}</div>}
              </div>
            )}

            {/* Prose / Live Streaming / Empty State */}
            <div aria-live="polite">
              {hasDraft ? (
                <article className="prose">
                  {paragraphs.map((p, i) => (
                    <p key={i}>
                      {p}
                      {isStreaming && i === paragraphs.length - 1 && (
                        <span className="stream-caret" aria-hidden="true" />
                      )}
                    </p>
                  ))}
                </article>
              ) : isStreaming ? (
                <div className="waiting-card">
                  <span className="status-dot status-dot--streaming" />
                  <span>
                    {activeChapter.thinking
                      ? '正在完成剧情构思，即将输出正文…'
                      : '正在连接 Qwen3-8B 开始创作…'}
                  </span>
                </div>
              ) : (
                <div className="empty-state">
                  <p className="empty-desc">
                    在下方输入本章剧情细纲即可开始流式写作；也可以先选一个开篇示例，体验当前 Qwen3-8B 的叙事风格。
                  </p>
                  <div className="starter-list">
                    {SAMPLE_PROMPTS.map((sample) => (
                      <button
                        key={sample.id}
                        type="button"
                        className="starter-item"
                        onClick={() => handleApplySample(sample)}
                      >
                        <span className="starter-main">
                          <span className="starter-title-row">
                            <span className="starter-title">《{sample.chapterTitle}》</span>
                            <span className="starter-genre">{sample.genre}</span>
                          </span>
                          <span className="starter-prompt">{sample.prompt}</span>
                        </span>
                        <span className="starter-arrow">
                          <span>试写</span>
                          <ArrowRight size={13} aria-hidden="true" />
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* Post-generation Clean Action Bar */}
            {hasDraft && !isStreaming && (
              <div className="prose-toolbar">
                <div className="toolbar-group">
                  <button
                    type="button"
                    className="btn btn--primary"
                    onClick={() => handleGenerate('continue')}
                  >
                    <Sparkle size={14} />
                    继续续写
                  </button>
                  <button type="button" className="btn" onClick={() => handleGenerate('write')}>
                    <ArrowsClockwise size={14} />
                    重新生成
                  </button>
                  <button
                    type="button"
                    className="btn"
                    disabled={isSummarizing}
                    onClick={handleSummarizeToRecap}
                  >
                    {isSummarizing ? '提炼中…' : '提炼入前情'}
                  </button>
                </div>
                <div className="toolbar-group">
                  <button type="button" className="btn btn--ghost" onClick={handleCopyProse}>
                    {copied ? <Check size={14} /> : <Copy size={14} />}
                    {copied ? '已复制' : '复制'}
                  </button>
                  <button type="button" className="btn btn--ghost" onClick={handleExportMarkdown}>
                    <DownloadSimple size={14} />
                    导出
                  </button>
                </div>
              </div>
            )}
          </div>
        </main>

        {/* Centered Floating Minimalist Prompt Composer */}
        <section className="composer-dock" aria-label="创作指令输入">
          <div className="composer-card">
            {params.styleId === 'custom' && (
              <div className="custom-style-box">
                <input
                  className="minimal-input"
                  placeholder="描述你期望的文风，例如：白描克制、少形容词、偏冷峻现实主义…"
                  value={params.customStyle}
                  onChange={(e) => setParams((prev) => ({ ...prev, customStyle: e.target.value }))}
                />
              </div>
            )}

            {advancedOpen && (
              <div className="advanced-panel">
                <div className="slider-item">
                  <div className="slider-head">
                    <label htmlFor="temp-range">创造度</label>
                    <span className="tabular">{params.temperature.toFixed(2)}</span>
                  </div>
                  <input
                    id="temp-range"
                    type="range"
                    min="0.2"
                    max="1.3"
                    step="0.05"
                    value={params.temperature}
                    onChange={(e) =>
                      setParams((prev) => ({ ...prev, temperature: Number(e.target.value) }))
                    }
                  />
                </div>
                <div className="slider-item">
                  <div className="slider-head">
                    <label htmlFor="topp-range">Top-P</label>
                    <span className="tabular">{params.topP.toFixed(2)}</span>
                  </div>
                  <input
                    id="topp-range"
                    type="range"
                    min="0.5"
                    max="1.0"
                    step="0.05"
                    value={params.topP}
                    onChange={(e) =>
                      setParams((prev) => ({ ...prev, topP: Number(e.target.value) }))
                    }
                  />
                </div>
                <div className="slider-item">
                  <div className="slider-head">
                    <label htmlFor="rep-range">去重惩罚</label>
                    <span className="tabular">{params.repetitionPenalty.toFixed(2)}</span>
                  </div>
                  <input
                    id="rep-range"
                    type="range"
                    min="1.0"
                    max="1.25"
                    step="0.01"
                    value={params.repetitionPenalty}
                    onChange={(e) =>
                      setParams((prev) => ({ ...prev, repetitionPenalty: Number(e.target.value) }))
                    }
                  />
                </div>
              </div>
            )}

            <label className="sr-only" htmlFor="prompt-input">
              本章剧情细纲或续写指令
            </label>
            <textarea
              id="prompt-input"
              ref={promptRef}
              className="composer-textarea"
              placeholder={
                hasDraft
                  ? '输入接下来的剧情走向，顺接末尾继续续写…'
                  : '输入本章剧情细纲、场景氛围或人物对话要求…'
              }
              value={activeChapter.prompt}
              onChange={(e) => updateActiveChapter({ prompt: e.target.value })}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                  e.preventDefault();
                  handleGenerate(primaryMode);
                }
              }}
            />

            <div className="composer-footer">
              <div className="composer-chips">
                {/* Style Selector */}
                <div className="popover-anchor" ref={styleMenuRef}>
                  <button
                    type="button"
                    className={`chip ${styleMenuOpen ? 'is-on' : ''}`}
                    onClick={() => {
                      setStyleMenuOpen((v) => !v);
                      setLengthMenuOpen(false);
                    }}
                    aria-haspopup="listbox"
                    aria-expanded={styleMenuOpen}
                  >
                    <span>{currentStyleLabel}</span>
                    <CaretDown size={11} />
                  </button>
                  {styleMenuOpen && (
                    <div className="popover popover--up" role="listbox" aria-label="选择文风">
                      <div className="popover-list">
                        {STYLE_PRESETS.map((s) => (
                          <button
                            key={s.id}
                            type="button"
                            role="option"
                            aria-selected={s.id === params.styleId}
                            className={`option-row ${s.id === params.styleId ? 'is-selected' : ''}`}
                            onClick={() => {
                              setParams((prev) => ({ ...prev, styleId: s.id }));
                              setStyleMenuOpen(false);
                            }}
                          >
                            <span className="option-top">{s.label}</span>
                            <span className="option-desc">{s.shortDesc}</span>
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                {/* Target Words Selector */}
                <div className="popover-anchor" ref={lengthMenuRef}>
                  <button
                    type="button"
                    className={`chip tabular ${lengthMenuOpen ? 'is-on' : ''}`}
                    onClick={() => {
                      setLengthMenuOpen((v) => !v);
                      setStyleMenuOpen(false);
                    }}
                    aria-haspopup="listbox"
                    aria-expanded={lengthMenuOpen}
                  >
                    <span>{params.targetWords} 字</span>
                    <CaretDown size={11} />
                  </button>
                  {lengthMenuOpen && (
                    <div className="popover popover--up popover--narrow" role="listbox" aria-label="目标字数">
                      <div className="popover-list">
                        {TARGET_WORD_OPTIONS.map((w) => (
                          <button
                            key={w}
                            type="button"
                            role="option"
                            aria-selected={w === params.targetWords}
                            className={`option-row ${w === params.targetWords ? 'is-selected' : ''}`}
                            onClick={() => {
                              setParams((prev) => ({ ...prev, targetWords: w }));
                              setLengthMenuOpen(false);
                            }}
                          >
                            <span className="option-top tabular">约 {w} 字</span>
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                {/* Qwen3 Thinking Toggle */}
                <button
                  type="button"
                  className={`chip ${params.enableThinking ? 'is-on' : ''}`}
                  onClick={() =>
                    setParams((prev) => ({ ...prev, enableThinking: !prev.enableThinking }))
                  }
                  aria-pressed={params.enableThinking}
                >
                  <Brain size={13} />
                  <span>思考 {params.enableThinking ? '开' : '关'}</span>
                </button>

                {prevChapter && (
                  <button
                    type="button"
                    className={`chip ${params.includePrevEnding ? 'is-on' : ''}`}
                    onClick={() =>
                      setParams((prev) => ({
                        ...prev,
                        includePrevEnding: !prev.includePrevEnding,
                      }))
                    }
                    aria-pressed={params.includePrevEnding}
                  >
                    <span>承接上章</span>
                  </button>
                )}

                <button
                  type="button"
                  className={`chip ${advancedOpen ? 'is-on' : ''}`}
                  onClick={() => setAdvancedOpen((v) => !v)}
                  aria-expanded={advancedOpen}
                  aria-label="采样参数"
                  title="采样参数"
                >
                  <SlidersHorizontal size={13} />
                </button>
              </div>

              <div className="composer-actions">
                {isStreaming && (
                  <span className="tabular" style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                    {liveTokens} tok
                  </span>
                )}
                {isStreaming ? (
                  <button type="button" className="stop-btn" onClick={handleStop}>
                    <Stop size={13} weight="fill" />
                    停止
                  </button>
                ) : (
                  <button
                    type="button"
                    className="send-btn"
                    onClick={() => handleGenerate(primaryMode)}
                  >
                    <ArrowUp size={14} weight="bold" />
                    <span>{hasDraft ? '续写' : '开始写作'}</span>
                  </button>
                )}
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* On-Demand Right Drawer: Telemetry & Draft Version Comparison */}
      {inspectorOpen && (
        <>
          <div
            className="inspector-backdrop"
            onClick={() => setInspectorOpen(false)}
            aria-hidden="true"
          />
          <aside className="inspector-drawer" aria-label="版本对照与生成信息">
            <div className="drawer-header">
              <h2 className="drawer-title">版本与生成信息</h2>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setInspectorOpen(false)}
                aria-label="关闭面板"
              >
                <X size={15} />
              </button>
            </div>

            <div className="side-section">
              <div className="side-head">
                <h3 className="side-title">当前稿件指标</h3>
                <FadersHorizontal size={13} style={{ color: 'var(--text-muted)' }} />
              </div>
              <div className="stat-list">
                <div className="stat-row">
                  <span className="stat-key">使用权重</span>
                  <span className="stat-val">{activeChapter.modelLabel}</span>
                </div>
                <div className="stat-row">
                  <span className="stat-key">模型 ID</span>
                  <span className="stat-val mono">{activeChapter.modelId}</span>
                </div>
                <div className="stat-row">
                  <span className="stat-key">字数</span>
                  <span className="stat-val tabular">
                    {charCount} / {params.targetWords}
                  </span>
                </div>
                <div className="stat-row">
                  <span className="stat-key">生成速率</span>
                  <span className="stat-val mono">
                    {activeChapter.tokensPerSec ? `${activeChapter.tokensPerSec} tok/s` : '—'}
                  </span>
                </div>
                <div className="stat-row">
                  <span className="stat-key">耗时</span>
                  <span className="stat-val mono">
                    {activeChapter.durationSec ? `${activeChapter.durationSec}s` : '—'}
                  </span>
                </div>
              </div>
            </div>

            <div className="side-section">
              <div className="side-head">
                <h3 className="side-title">同章历史版本（用于对比原版与 LoRA）</h3>
                <span className="tabular" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  {activeChapter.snapshots.length}
                </span>
              </div>

              {activeChapter.snapshots.length > 0 ? (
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
                        <span className="tabular" style={{ color: 'var(--text-muted)' }}>
                          {snap.charCount} 字
                        </span>
                      </div>
                      <div className="snapshot-sub">
                        <span className="tabular">{formatTime(snap.createdAt)}</span> · {snap.styleLabel}
                      </div>
                    </button>
                  ))}
                </div>
              ) : (
                <p style={{ fontSize: 12.5, color: 'var(--text-muted)', lineHeight: 1.65, margin: 0 }}>
                  同一章节点击「重新生成」或切换原版 Qwen3-8B 与 LoRA 权重后，旧稿会自动保存在此，方便随时回看对比。
                </p>
              )}
            </div>
          </aside>
        </>
      )}

      {toast && (
        <div className="toast" role="status" aria-live="polite">
          <span>{toast}</span>
        </div>
      )}
    </div>
  );
}
