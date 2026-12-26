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
  GlobeHemisphereWest,
  LockSimple,
  Plus,
  SidebarSimple,
  SlidersHorizontal,
  Sparkle,
  Stop,
  Trash,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import { SAMPLE_PROMPTS, STYLE_PRESETS, TARGET_WORD_OPTIONS } from '../data/presets';
import { api } from '../lib/api';
import { streamNovelCompletion } from '../lib/stream';
import type {
  Chapter,
  DraftSnapshot,
  ModelsResponse,
  NovelWorkspace,
  SamplePrompt,
  WritingParams,
} from '../types';

interface WriteViewProps {
  modelsData: ModelsResponse | null;
  onRefreshModels: () => void;
  selectedModelId: string;
  onSelectModelId: (id: string) => void;
  showToast: (msg: string) => void;
}

function countProseChars(text: string): number {
  return text.replace(/\s+/g, '').length;
}

function formatTime(ts: number): string {
  const d = new Date(ts);
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

export const WriteView: React.FC<WriteViewProps> = ({
  modelsData,
  onRefreshModels,
  selectedModelId,
  onSelectModelId,
  showToast,
}) => {
  const [loading, setLoading] = useState(true);
  const [novel, setNovel] = useState<NovelWorkspace | null>(null);
  const [chapters, setChapters] = useState<Chapter[]>([]);
  const [activeChapterId, setActiveChapterId] = useState<string>('');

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
  const [styleMenuOpen, setStyleMenuOpen] = useState(false);
  const [lengthMenuOpen, setLengthMenuOpen] = useState(false);
  const [copied, setCopied] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const readerScrollRef = useRef<HTMLDivElement | null>(null);
  const modelMenuRef = useRef<HTMLDivElement | null>(null);
  const styleMenuRef = useRef<HTMLDivElement | null>(null);
  const lengthMenuRef = useRef<HTMLDivElement | null>(null);
  const promptRef = useRef<HTMLTextAreaElement | null>(null);

  const novelSaveTimer = useRef<number | null>(null);
  const chapterSaveTimer = useRef<number | null>(null);

  useEffect(() => {
    let alive = true;
    api
      .workspace()
      .then((res) => {
        if (!alive) return;
        setNovel(res.novel);
        setChapters(res.chapters);
        if (res.chapters.length > 0) setActiveChapterId(res.chapters[0].id);
      })
      .catch((err) => {
        if (alive) setErrorMsg(err?.message || '加载文稿失败');
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    const onMouseDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (modelMenuOpen && modelMenuRef.current && !modelMenuRef.current.contains(target)) {
        setModelMenuOpen(false);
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
  }, [modelMenuOpen, styleMenuOpen, lengthMenuOpen]);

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

  const scheduleNovelSave = useCallback((nextNovel: NovelWorkspace) => {
    if (novelSaveTimer.current) window.clearTimeout(novelSaveTimer.current);
    novelSaveTimer.current = window.setTimeout(() => {
      api.updateNovel(nextNovel.id, nextNovel).catch(() => {});
    }, 500);
  }, []);

  const scheduleChapterSave = useCallback((chapter: Chapter, immediate = false) => {
    if (chapterSaveTimer.current) window.clearTimeout(chapterSaveTimer.current);
    const run = () => {
      api.updateChapter(chapter.id, chapter).catch(() => {});
    };
    if (immediate) run();
    else chapterSaveTimer.current = window.setTimeout(run, 500);
  }, []);

  const updateNovelField = (patch: Partial<NovelWorkspace>) => {
    if (!novel) return;
    const next = { ...novel, ...patch, updatedAt: Date.now() };
    setNovel(next);
    scheduleNovelSave(next);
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

  const baseModelId = modelsData?.baseModel || 'Qwen/Qwen3-8B';
  const myLoras = useMemo(
    () => (modelsData?.adapters || []).filter((a) => a.isOwner),
    [modelsData]
  );
  const sharedLoras = useMemo(
    () => (modelsData?.adapters || []).filter((a) => !a.isOwner && a.isShared),
    [modelsData]
  );

  const currentModelDisplay = useMemo(() => {
    if (selectedModelId === baseModelId || selectedModelId === 'Qwen/Qwen3-8B') {
      return {
        id: baseModelId,
        label: 'Edda Base',
        badge: 'Base',
        kind: 'base' as const,
        mounted: Boolean(modelsData?.connected),
      };
    }
    const found = (modelsData?.adapters || []).find((a) => a.adapterKey === selectedModelId);
    if (found) {
      return {
        id: found.adapterKey,
        label: found.name,
        badge: found.isOwner ? '我的 LoRA' : `共享 · ${found.ownerName}`,
        kind: 'lora' as const,
        mounted: found.mounted,
      };
    }
    return {
      id: baseModelId,
      label: 'Edda Base',
      badge: 'Base',
      kind: 'base' as const,
      mounted: Boolean(modelsData?.connected),
    };
  }, [selectedModelId, baseModelId, modelsData]);

  const handleAddChapter = async () => {
    if (!novel) return;
    try {
      const res = await api.createChapter(novel.id, {
        modelId: currentModelDisplay.id,
        modelLabel: currentModelDisplay.label,
      });
      setChapters((prev) => [...prev, res.chapter]);
      setActiveChapterId(res.chapter.id);
      setMobileSidebarOpen(false);
      showToast(`已新建第 ${res.chapter.number} 章`);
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

  const handleApplySample = (sample: SamplePrompt) => {
    if (!novel || !activeChapter) return;
    updateNovelField({
      title: novel.title === '未命名长篇' ? sample.chapterTitle : novel.title,
      worldSetting: sample.worldSetting,
      characters: sample.characters,
      recap: sample.recap,
    });
    setParams((prev) => ({ ...prev, styleId: sample.styleId }));
    updateActiveChapter(
      {
        title: `第${activeChapter.number}章　${sample.chapterTitle}`,
        prompt: sample.prompt,
      },
      true
    );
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
      '你是 Edda，一位注重叙事节奏与文学细节的中文长篇小说作家。',
      '写作准则：直接输出高质量小说正文，不要写开场白或结尾总结，不要用 Markdown 标题或列表符号，以自然段落呈现。',
      styleGuide,
      `字数目标：本次输出约 ${params.targetWords} 中文字符，保持场景完整与自然收束。`,
    ].filter(Boolean);

    if (novel?.injectIntoPrompt) {
      const loreBlocks: string[] = [];
      if (novel.title.trim() && novel.title !== '未命名长篇') {
        loreBlocks.push(`【作品名】${novel.title.trim()}`);
      }
      if (novel.worldSetting.trim()) loreBlocks.push(`【世界观与基调】\n${novel.worldSetting.trim()}`);
      if (novel.characters.trim()) loreBlocks.push(`【核心人物设定】\n${novel.characters.trim()}`);
      if (novel.recap.trim()) loreBlocks.push(`【前情提要】\n${novel.recap.trim()}`);
      if (loreBlocks.length > 0) {
        systemParts.push(`\n请遵循以下长篇连续设定：\n${loreBlocks.join('\n\n')}`);
      }
    }

    const messages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }> = [
      { role: 'system', content: systemParts.join('\n') },
    ];

    if (mode === 'continue' && activeChapter?.content.trim()) {
      const tail = activeChapter.content.trim().slice(-1800);
      messages.push({
        role: 'user',
        content: `当前章节「${activeChapter.title}」已写正文末尾：\n\n${tail}\n\n请无缝顺接继续往下写${
          userPrompt.trim() ? `，后续剧情要求：${userPrompt.trim()}` : '，自然推进冲突与细节。'
        }\n注意：直接从下一句或下一段续写，不要重复已写句子。`,
      });
    } else if (activeChapter) {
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
    if (isStreaming || !activeChapter) return;

    const promptText = activeChapter.prompt.trim();
    if (mode === 'write' && !promptText) {
      setErrorMsg('请先输入本章剧情细纲或写作指令，或点击上方示例开篇试写。');
      promptRef.current?.focus();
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

    const activeStyleLabel =
      params.styleId === 'custom'
        ? params.customStyle.trim() || '自定义文风'
        : STYLE_PRESETS.find((s) => s.id === params.styleId)?.label || '白描冷峻';

    const chapterId = activeChapter.id;
    updateActiveChapter({
      content: baseContent,
      thinking: '',
      modelId: currentModelDisplay.id,
      modelLabel: currentModelDisplay.label,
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
        model: currentModelDisplay.id,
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
              ch.id === chapterId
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

      const finalPatch: Partial<Chapter> = {
        content: baseContent + result.content,
        thinking: result.thinking,
        tokensPerSec: result.tokensPerSec,
        durationSec: result.durationSec,
        modelId: currentModelDisplay.id,
        modelLabel: currentModelDisplay.label,
        styleId: params.styleId,
        styleLabel: activeStyleLabel,
        targetWords: params.targetWords,
        thinkingEnabled: params.enableThinking,
        snapshots: nextSnapshots,
      };
      setChapters((prev) =>
        prev.map((ch) => {
          if (ch.id !== chapterId) return ch;
          const next = { ...ch, ...finalPatch, updatedAt: Date.now() };
          scheduleChapterSave(next, true);
          return next;
        })
      );
      onRefreshModels();
    } catch (err: any) {
      if (err?.name === 'AbortError') {
        showToast('已停止生成，已输出内容已保存');
        const current = chapters.find((c) => c.id === chapterId);
        if (current) scheduleChapterSave(current, true);
      } else {
        setErrorMsg(err?.message || '生成失败，请检查 GPU 节点是否在线。');
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
    }
  };

  const handleSummarizeToRecap = async () => {
    if (!activeChapter?.content.trim() || !novel || isStreaming || isSummarizing) return;
    setIsSummarizing(true);
    const controller = new AbortController();
    try {
      const res = await streamNovelCompletion({
        model: baseModelId,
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
        updateNovelField({
          recap: novel.recap.trim()
            ? `${novel.recap.trim()}\n\n[${activeChapter.title}] ${res.content.trim()}`
            : `[${activeChapter.title}] ${res.content.trim()}`,
        });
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
    if (!novel) return;
    const md = [
      `# ${novel.title}`,
      '',
      ...chapters.flatMap((c) => [`## ${c.title}`, '', c.content.trim() || '（待撰写）', '']),
    ].join('\n');
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${novel.title || 'edda-novel'}.md`;
    a.click();
    URL.revokeObjectURL(url);
    showToast('已导出 Markdown 全书稿件');
  };

  if (loading || !novel || !activeChapter) {
    return (
      <div className="page-loading">
        <span>正在载入创作空间…</span>
      </div>
    );
  }

  const charCount = countProseChars(activeChapter.content);
  const paragraphs = activeChapter.content
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);
  const hasDraft = paragraphs.length > 0;
  const primaryMode: 'write' | 'continue' = hasDraft ? 'continue' : 'write';
  const hasAnyLore = Boolean(
    novel.worldSetting.trim() || novel.characters.trim() || novel.recap.trim()
  );
  const currentStyleLabel =
    STYLE_PRESETS.find((s) => s.id === params.styleId)?.label || '白描冷峻';

  return (
    <div className={`write-shell ${sidebarCollapsed ? 'is-sidebar-collapsed' : ''}`}>
      {mobileSidebarOpen && (
        <div
          className="inspector-backdrop"
          onClick={() => setMobileSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Left Clean Sidebar */}
      <aside className={`sidebar ${mobileSidebarOpen ? 'is-mobile-open' : ''}`} aria-label="章节与故事设定">
        <div className="sidebar-subtop">
          <span className="side-title">我的文稿</span>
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

        <div className="sidebar-scroll">
          <div className="side-section">
            <label className="sr-only" htmlFor="book-title">
              作品名称
            </label>
            <input
              id="book-title"
              className="book-input"
              value={novel.title}
              onChange={(e) => updateNovelField({ title: e.target.value })}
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

          {/* Story Bible */}
          <div className="side-section">
            <div className="side-head">
              <h2 className="side-title">故事设定集</h2>
              <button
                type="button"
                className="link-btn"
                onClick={() => setBibleExpanded((v) => !v)}
              >
                {bibleExpanded ? '收起' : '编辑'}
              </button>
            </div>

            <div className="bible-card">
              <label className="bible-toggle">
                <span>自动注入提示词</span>
                <input
                  type="checkbox"
                  checked={novel.injectIntoPrompt}
                  onChange={(e) => updateNovelField({ injectIntoPrompt: e.target.checked })}
                />
              </label>

              {!bibleExpanded ? (
                <div className="bible-preview">
                  {hasAnyLore ? (
                    <>
                      {novel.worldSetting.trim() && (
                        <div className="bible-preview-line">
                          <strong>世界</strong>
                          {novel.worldSetting}
                        </div>
                      )}
                      {novel.characters.trim() && (
                        <div className="bible-preview-line">
                          <strong>人物</strong>
                          {novel.characters}
                        </div>
                      )}
                      {novel.recap.trim() && (
                        <div className="bible-preview-line">
                          <strong>前情</strong>
                          {novel.recap}
                        </div>
                      )}
                    </>
                  ) : (
                    <span>点击「编辑」填写世界观、人物表与前情提要，服务器自动按账号保存。</span>
                  )}
                </div>
              ) : (
                <>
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
                  <div className="field-group">
                    <label className="field-label" htmlFor="bible-chars">
                      人物小传
                    </label>
                    <textarea
                      id="bible-chars"
                      className="minimal-textarea"
                      rows={3}
                      value={novel.characters}
                      onChange={(e) => updateNovelField({ characters: e.target.value })}
                      placeholder="角色姓名、性格与当前立场…"
                    />
                  </div>
                  <div className="field-group">
                    <div className="field-label-row">
                      <label className="field-label" htmlFor="bible-recap">
                        前情提要
                      </label>
                      <button
                        type="button"
                        className="link-btn"
                        disabled={!activeChapter.content.trim() || isStreaming || isSummarizing}
                        onClick={handleSummarizeToRecap}
                      >
                        {isSummarizing ? '提炼中…' : '提炼本章'}
                      </button>
                    </div>
                    <textarea
                      id="bible-recap"
                      className="minimal-textarea"
                      rows={3}
                      value={novel.recap}
                      onChange={(e) => updateNovelField({ recap: e.target.value })}
                      placeholder="已发生的剧情摘要与伏笔…"
                    />
                  </div>
                </>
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

            {/* Model & LoRA Switcher Pill */}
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
                    modelsData?.connected ? 'status-dot--ok' : 'status-dot--warn'
                  }`}
                />
                <span className="model-pill-name">{currentModelDisplay.label}</span>
                <span
                  className={`model-tag ${
                    currentModelDisplay.kind === 'lora' ? 'model-tag--lora' : ''
                  }`}
                >
                  {currentModelDisplay.badge}
                </span>
                <CaretDown size={13} style={{ color: 'var(--text-muted)' }} />
              </button>

              {modelMenuOpen && (
                <div className="popover" role="listbox" aria-label="选择推理模型或 LoRA">
                  <div className="popover-head">
                    <span>选择基座或 LoRA 权重</span>
                    <button
                      type="button"
                      className="link-btn"
                      onClick={() => onRefreshModels()}
                    >
                      <ArrowsClockwise size={12} style={{ verticalAlign: -1, marginRight: 3 }} />
                      刷新
                    </button>
                  </div>

                  <div className="popover-list">
                    <button
                      type="button"
                      role="option"
                      aria-selected={currentModelDisplay.id === baseModelId}
                      className={`option-row ${
                        currentModelDisplay.id === baseModelId ? 'is-selected' : ''
                      }`}
                      onClick={() => {
                        onSelectModelId(baseModelId);
                        setModelMenuOpen(false);
                      }}
                    >
                      <div className="option-top">
                        <span className="option-top-left">
                          <span>Edda Base</span>
                          <span className="model-tag">Base</span>
                        </span>
                        <span
                          className={`option-status ${
                            modelsData?.connected ? 'option-status--ok' : 'option-status--warn'
                          }`}
                        >
                          {modelsData?.connected ? '在线' : '等待 GPU'}
                        </span>
                      </div>
                      <span className="option-meta">{baseModelId}</span>
                      <span className="option-desc">原版基座模型，支持直出与深度思考双模式。</span>
                    </button>

                    {myLoras.length > 0 && (
                      <>
                        <div className="popover-group-label">我的 LoRA 权重</div>
                        {myLoras.map((ad) => (
                          <button
                            key={ad.id}
                            type="button"
                            role="option"
                            aria-selected={currentModelDisplay.id === ad.adapterKey}
                            className={`option-row ${
                              currentModelDisplay.id === ad.adapterKey ? 'is-selected' : ''
                            }`}
                            onClick={() => {
                              onSelectModelId(ad.adapterKey);
                              setModelMenuOpen(false);
                            }}
                          >
                            <div className="option-top">
                              <span className="option-top-left">
                                <span>{ad.name}</span>
                                <span className="model-tag model-tag--lora">
                                  {ad.isShared ? (
                                    <GlobeHemisphereWest size={11} style={{ marginRight: 3 }} />
                                  ) : (
                                    <LockSimple size={11} style={{ marginRight: 3 }} />
                                  )}
                                  {ad.isShared ? '已共享' : '私有'}
                                </span>
                              </span>
                              <span
                                className={`option-status ${
                                  ad.mounted ? 'option-status--ok' : ''
                                }`}
                              >
                                {ad.mounted ? '已热挂载' : '按需加载'}
                              </span>
                            </div>
                            <span className="option-meta">
                              {ad.adapterKey}
                              {ad.finalLoss != null ? ` · loss ${ad.finalLoss.toFixed(3)}` : ''}
                            </span>
                          </button>
                        ))}
                      </>
                    )}

                    {sharedLoras.length > 0 && (
                      <>
                        <div className="popover-group-label">团队共享 LoRA</div>
                        {sharedLoras.map((ad) => (
                          <button
                            key={ad.id}
                            type="button"
                            role="option"
                            aria-selected={currentModelDisplay.id === ad.adapterKey}
                            className={`option-row ${
                              currentModelDisplay.id === ad.adapterKey ? 'is-selected' : ''
                            }`}
                            onClick={() => {
                              onSelectModelId(ad.adapterKey);
                              setModelMenuOpen(false);
                            }}
                          >
                            <div className="option-top">
                              <span className="option-top-left">
                                <span>{ad.name}</span>
                                <span className="model-tag">{ad.ownerName}</span>
                              </span>
                              <span
                                className={`option-status ${
                                  ad.mounted ? 'option-status--ok' : ''
                                }`}
                              >
                                {ad.mounted ? '已热挂载' : '按需加载'}
                              </span>
                            </div>
                            <span className="option-meta">
                              {ad.adapterKey}
                              {ad.finalLoss != null ? ` · loss ${ad.finalLoss.toFixed(3)}` : ''}
                            </span>
                          </button>
                        ))}
                      </>
                    )}

                    {myLoras.length === 0 && sharedLoras.length === 0 && (
                      <div className="popover-hint">
                        还没有可用的 LoRA 权重。去「训练」完成一次微调后，权重会自动出现在这里。
                      </div>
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
              <span className="desktop-text">版本与信息</span>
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
                章节标题
              </label>
              <input
                id="chapter-title"
                className="chapter-title-input"
                value={activeChapter.title}
                onChange={(e) => updateActiveChapter({ title: e.target.value })}
                placeholder="输入章节标题…"
              />
              <div className="chapter-meta">
                {charCount > 0 && <span className="tabular">{charCount} 字</span>}
                {isStreaming && liveTokens > 0 && (
                  <span className="mono">{liveTokens} tok</span>
                )}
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
                  {activeChapter.thinking
                    ? '已完成叙事构思，即将落笔正文…'
                    : `正在调用 ${currentModelDisplay.label}…`}
                </span>
              </div>
            ) : (
              <section className="empty-state">
                <p className="empty-desc">
                  在下方写下这一章的剧情细纲或场景指令即可开始；也可从下面任选一段开篇示例，快速测试基座与微调 LoRA 的文风差异。
                </p>
                <div className="starter-list">
                  {SAMPLE_PROMPTS.map((sp) => (
                    <button
                      key={sp.id}
                      type="button"
                      className="starter-item"
                      onClick={() => handleApplySample(sp)}
                    >
                      <div className="starter-main">
                        <div className="starter-title-row">
                          <span className="starter-title">{sp.chapterTitle}</span>
                          <span className="starter-genre">{sp.genre}</span>
                        </div>
                        <span className="starter-prompt">{sp.prompt}</span>
                      </div>
                      <span className="starter-arrow">
                        载入
                        <ArrowRight size={13} />
                      </span>
                    </button>
                  ))}
                </div>
              </section>
            )}

            {hasDraft && !isStreaming && (
              <div className="prose-toolbar">
                <div className="toolbar-group">
                  <button
                    type="button"
                    className="btn"
                    onClick={() => handleGenerate('continue')}
                  >
                    <Sparkle size={14} />
                    顺接续写
                  </button>
                  <button
                    type="button"
                    className="btn btn--ghost"
                    onClick={() => handleGenerate('write')}
                  >
                    重新生成本章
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
                    onClick={handleSummarizeToRecap}
                    disabled={isSummarizing}
                  >
                    <BookOpenText size={14} />
                    {isSummarizing ? '提炼中…' : '提炼前情'}
                  </button>
                  <button type="button" className="btn btn--ghost" onClick={handleExportMarkdown}>
                    <DownloadSimple size={14} />
                    导出
                  </button>
                </div>
              </div>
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
                  ? '输入接下来的剧情走向，点击续写（⌘/Ctrl + Enter）；留空将顺接当前文风继续写…'
                  : '输入本章剧情细纲、场景冲突或对白提示…（⌘/Ctrl + Enter 开始生成）'
              }
              disabled={isStreaming}
            />

            {params.styleId === 'custom' && (
              <div className="custom-style-box">
                <input
                  className="minimal-input"
                  value={params.customStyle}
                  onChange={(e) => setParams((p) => ({ ...p, customStyle: e.target.value }))}
                  placeholder="自定义文风描述（例：汪曾祺式的冲淡白描，少形容词，注重器物与气候）"
                />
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
                <div className="slider-item">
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
              </div>
            )}

            <div className="composer-footer">
              <div className="composer-chips">
                <div className="popover-anchor" ref={styleMenuRef}>
                  <button
                    type="button"
                    className={`chip ${styleMenuOpen ? 'is-on' : ''}`}
                    onClick={() => setStyleMenuOpen((v) => !v)}
                    aria-expanded={styleMenuOpen}
                  >
                    <span>{currentStyleLabel}</span>
                    <CaretDown size={11} />
                  </button>
                  {styleMenuOpen && (
                    <div className="popover popover--up" role="listbox" aria-label="文风选择">
                      <div className="popover-list">
                        {STYLE_PRESETS.map((s) => (
                          <button
                            key={s.id}
                            type="button"
                            role="option"
                            aria-selected={params.styleId === s.id}
                            className={`option-row ${params.styleId === s.id ? 'is-selected' : ''}`}
                            onClick={() => {
                              setParams((p) => ({ ...p, styleId: s.id }));
                              setStyleMenuOpen(false);
                            }}
                          >
                            <div className="option-top">
                              <span>{s.label}</span>
                              {params.styleId === s.id && <Check size={13} />}
                            </div>
                            <span className="option-desc">{s.shortDesc}</span>
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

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
                              <span className="tabular">{w} 字</span>
                              {params.targetWords === w && <Check size={13} />}
                            </div>
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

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
                    <span>{hasDraft ? '续写' : '生成'}</span>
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
          <aside className="inspector-drawer" aria-label="版本记录与模型信息">
            <div className="drawer-header">
              <h2 className="drawer-title">版本与运行信息</h2>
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
                  <span className="stat-key">推理节点</span>
                  <span className="stat-val mono">
                    {modelsData?.activeWorker?.gpuName || '离线 / 训练占用'}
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
                <div className="stat-row">
                  <span className="stat-key">耗时</span>
                  <span className="stat-val mono">
                    {activeChapter.durationSec ? `${activeChapter.durationSec}s` : '—'}
                  </span>
                </div>
              </div>
            </div>

            <div className="side-section">
              <span className="side-title">
                历史版本快照（{activeChapter.snapshots?.length || 0}）
              </span>
              {!activeChapter.snapshots || activeChapter.snapshots.length === 0 ? (
                <p style={{ fontSize: 12.5, color: 'var(--text-muted)', margin: 0 }}>
                  当你切换原版基座与 LoRA 重新生成同一章时，旧稿会自动保存在这里，方便随时对比回退。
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
                        {snap.styleLabel} · {snap.charCount} 字
                        {snap.tokensPerSec ? ` · ${snap.tokensPerSec} tok/s` : ''}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div className="side-section">
              <span className="side-title">上下文衔接</span>
              <label className="bible-toggle" style={{ padding: '4px 2px' }}>
                <span>自动参考上一章结尾</span>
                <input
                  type="checkbox"
                  checked={params.includePrevEnding}
                  onChange={(e) =>
                    setParams((p) => ({ ...p, includePrevEnding: e.target.checked }))
                  }
                />
              </label>
            </div>
          </aside>
        </>
      )}
    </div>
  );
};
