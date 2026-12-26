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
  Plus,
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
  SAMPLE_PROMPTS,
  STYLE_PRESETS,
  TARGET_WORD_OPTIONS,
} from '../data/presets';
import { api } from '../lib/api';
import { streamNovelCompletion } from '../lib/stream';
import type {
  Chapter,
  CharacterCard,
  DraftSnapshot,
  LoraAdapter,
  ModelsResponse,
  NovelWorkspace,
  RetrievedSnippet,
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
    targetWords: 2000,
    enableThinking: true,
    temperature: 0.8,
    topP: 0.9,
    repetitionPenalty: 1.05,
    includePrevEnding: true,
    enableMemoryRetrieval: true,
  });

  const [isStreaming, setIsStreaming] = useState(false);
  const [isSummarizing, setIsSummarizing] = useState(false);
  const [switchingModel, setSwitchingModel] = useState(false);
  const [liveTokens, setLiveTokens] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lastRetrieved, setLastRetrieved] = useState<RetrievedSnippet[]>([]);

  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [memoryTab, setMemoryTab] = useState<'theme' | 'chars' | 'ledger'>('theme');
  const [thinkingOpen, setThinkingOpen] = useState(true);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [customBaseInput, setCustomBaseInput] = useState('');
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

  const scheduleNovelSave = useCallback((nextNovel: NovelWorkspace) => {
    if (novelSaveTimer.current) window.clearTimeout(novelSaveTimer.current);
    novelSaveTimer.current = window.setTimeout(() => {
      api.updateNovel(nextNovel.id, nextNovel).catch(() => {});
    }, 450);
  }, []);

  const scheduleChapterSave = useCallback((chapter: Chapter, immediate = false) => {
    if (chapterSaveTimer.current) window.clearTimeout(chapterSaveTimer.current);
    const run = () => {
      api.updateChapter(chapter.id, chapter).catch(() => {});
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
    // Default thinking off for fine-tuned prose models to preserve style fidelity
    if (params.enableThinking) {
      setParams((p) => ({ ...p, enableThinking: false }));
      showToast(`已选「${ad.name}」，已默认关闭思考模式以保持微调文风（可手动重开）`);
    }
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

  const handleAddChapter = async () => {
    if (!novel) return;
    try {
      const res = await api.createChapter(novel.id, {
        modelId: currentModelDisplay.id,
        modelLabel: currentModelDisplay.label,
        targetWords: params.targetWords,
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
      theme: sample.theme,
      worldSetting: sample.worldSetting,
      characters: sample.characters,
      characterCards: sample.characterCards,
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
    showToast(`已载入「${sample.chapterTitle}」四层设定与细纲`);
  };

  const buildMessages = (
    userPrompt: string,
    mode: 'write' | 'continue',
    snippets: RetrievedSnippet[]
  ): Array<{ role: 'system' | 'user' | 'assistant'; content: string }> => {
    const preset = STYLE_PRESETS.find((s) => s.id === params.styleId);
    const styleGuide =
      params.styleId === 'custom'
        ? params.customStyle.trim()
          ? `文风要求：${params.customStyle.trim()}`
          : ''
        : preset?.instruction || '';

    // Cap single-pass generation target for long 6000-8000 char chapters into disciplined scenes
    const sceneTarget =
      params.targetWords >= 4000
        ? Math.min(2500, Math.max(1800, params.targetWords - countProseChars(activeChapter?.content || '')))
        : params.targetWords;

    const systemParts = [
      '你是 Edda，一位注重长篇连贯性、人物性格一致性与文学细节的中文小说作家。',
      '写作准则：直接输出高质量小说正文，不要写开场白或结尾总结，不要用 Markdown 标题或列表符号，以自然段落呈现；严格遵守全书主旨与每位角色的性格底线、说话口癖，绝不 OOC。',
      styleGuide,
      params.targetWords >= 4000
        ? `字数节奏：本章总目标约 ${params.targetWords} 字，本次请专注写透当前场次（约 ${sceneTarget} 中文字符），保留后续场次的展开空间，不要强行草率收尾。`
        : `字数目标：本次输出约 ${sceneTarget} 中文字符，保持场景完整与自然收束。`,
    ].filter(Boolean);

    if (novel?.injectIntoPrompt) {
      const loreBlocks: string[] = [];
      if (novel.title.trim() && novel.title !== '未命名长篇') {
        loreBlocks.push(`【作品名】${novel.title.trim()}`);
      }
      // Layer 1: Immutable Theme Anchor
      if (novel.theme?.trim()) {
        loreBlocks.push(`【全书主旨与不可违背底线】\n${novel.theme.trim()}`);
      }
      if (novel.worldSetting.trim()) {
        loreBlocks.push(`【世界观与时代基调】\n${novel.worldSetting.trim()}`);
      }
      // Layer 2: Structured Character State Cards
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
      } else if (novel.characters.trim()) {
        loreBlocks.push(`【核心人物设定】\n${novel.characters.trim()}`);
      }

      // Layer 3: Per-chapter Chronological Event Ledger & Foreshadowing
      if (earlierChaptersWithLedger.length > 0) {
        const ledgerLines = earlierChaptersWithLedger.map((c) => {
          const sum = c.summary?.trim() ? c.summary.trim() : '';
          const fore = c.foreshadowing?.trim() ? `（伏笔：${c.foreshadowing.trim()}）` : '';
          return `[第${c.number}章 ${c.title}] ${sum}${fore}`;
        });
        loreBlocks.push(`【前序事件账本与伏笔】\n${ledgerLines.join('\n')}`);
      } else if (novel.recap.trim()) {
        loreBlocks.push(`【前情提要】\n${novel.recap.trim()}`);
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

    const messages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }> = [
      { role: 'system', content: systemParts.join('\n') },
    ];

    if (mode === 'continue' && activeChapter?.content.trim()) {
      const tail = activeChapter.content.trim().slice(-2500);
      messages.push({
        role: 'user',
        content: `当前章节「${activeChapter.title}」已写正文末尾（已累计 ${countProseChars(
          activeChapter.content
        )} 字）：\n\n${tail}\n\n请无缝顺接写下一场戏${
          userPrompt.trim() ? `，本场剧情细纲与指令：${userPrompt.trim()}` : '，自然推进冲突与人物细节。'
        }\n注意：直接从下一句或下一段续写，不要重复已写句子。`,
      });
    } else if (activeChapter) {
      const prevTail =
        params.includePrevEnding && prevChapter?.content.trim()
          ? `\n\n【上一章末尾衔接片段】\n${prevChapter.content.trim().slice(-2000)}`
          : '';
      messages.push({
        role: 'user',
        content: `章节标题：${activeChapter.title}${prevTail}\n\n【本场剧情细纲与指令】\n${userPrompt.trim()}`,
      });
    }

    return messages;
  };

  const handleGenerate = async (mode: 'write' | 'continue' = 'write') => {
    if (isStreaming || !activeChapter || !novel) return;

    const promptText = activeChapter.prompt.trim();
    if (mode === 'write' && !promptText) {
      setErrorMsg('请先输入本章剧情细纲或场次指令，或点击上方示例开篇试写。');
      promptRef.current?.focus();
      return;
    }

    setErrorMsg(null);
    setIsStreaming(true);
    setLiveTokens(0);

    // Fetch lightweight cross-chapter historical prose snippets before streaming
    let retrieved: RetrievedSnippet[] = [];
    if (novel.injectIntoPrompt && params.enableMemoryRetrieval && activeChapter.number > 1) {
      try {
        const ret = await api.retrieveContext(novel.id, {
          currentChapterNumber: activeChapter.number,
          prompt: `${promptText}\n${activeChapter.content.slice(-400)}`,
          characterCards: novel.characterCards,
          maxSnippets: 4,
        });
        retrieved = ret.snippets || [];
        setLastRetrieved(retrieved);
      } catch {
        setLastRetrieved([]);
      }
    } else {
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

    const effectiveSceneWords = params.targetWords >= 4000 ? 2500 : params.targetWords;
    const estimatedMaxTokens = Math.min(
      8192,
      Math.round(effectiveSceneWords * 1.45) + (params.enableThinking ? 1400 : 400)
    );

    try {
      const result = await streamNovelCompletion({
        model: currentModelDisplay.id,
        messages: buildMessages(promptText, mode, retrieved),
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
      setIsStreaming(false);
    }
  };

  // Extract chapter summary + foreshadowing + character state updates in one pass
  const handleExtractChapterMemory = async () => {
    if (!activeChapter?.content.trim() || !novel || isStreaming || isSummarizing) return;
    setIsSummarizing(true);
    const controller = new AbortController();
    const existingCardNames = (novel.characterCards || []).map((c) => c.name).filter(Boolean);

    try {
      const res = await streamNovelCompletion({
        model: activeBaseModel,
        messages: [
          {
            role: 'system',
            content:
              '你是长篇小说记忆整理编辑。请阅读本章正文，严格输出一个合法 JSON 对象（不要额外说明文字），格式如下：\n' +
              '{\n' +
              '  "summary": "200-320字紧凑事件账本，按时间顺序保留关键行动、信息披露与关系变化",\n' +
              '  "foreshadowing": "本章埋设或回收的伏笔/悬念清单（50-120字，无则留空字符串）",\n' +
              '  "characterUpdates": [{"name": "角色名", "currentState": "本章结束时的处境与情绪", "relationships": "最新人物关系变动（无变动留空）"}]\n' +
              '}',
          },
          {
            role: 'user',
            content:
              (existingCardNames.length > 0 ? `【已有角色卡名录】${existingCardNames.join('、')}\n` : '') +
              `【章节】第${activeChapter.number}章 ${activeChapter.title}\n\n${activeChapter.content.slice(0, 9000)}`,
          },
        ],
        temperature: 0.25,
        topP: 0.85,
        repetitionPenalty: 1.0,
        maxTokens: 900,
        enableThinking: false,
        signal: controller.signal,
        onDelta: () => {},
      });

      const parsed = JSON.parse(stripJsonFence(res.content));
      const nextSummary = String(parsed?.summary || '').trim();
      const nextForeshadow = String(parsed?.foreshadowing || '').trim();
      if (nextSummary || nextForeshadow) {
        updateActiveChapter(
          {
            summary: nextSummary || activeChapter.summary,
            foreshadowing: nextForeshadow,
          },
          true
        );
      }

      const updates: Array<{ name?: string; currentState?: string; relationships?: string }> =
        Array.isArray(parsed?.characterUpdates) ? parsed.characterUpdates : [];
      if (updates.length > 0) {
        const nextCards = [...(novel.characterCards || [])];
        for (const u of updates) {
          const uname = String(u?.name || '').trim();
          if (!uname) continue;
          const idx = nextCards.findIndex((c) => c.name.trim() === uname);
          if (idx !== -1) {
            nextCards[idx] = {
              ...nextCards[idx],
              currentState: String(u.currentState || '').trim() || nextCards[idx].currentState,
              relationships: String(u.relationships || '').trim() || nextCards[idx].relationships,
            };
          } else {
            nextCards.push({
              id: `char_${Date.now().toString(36)}_${nextCards.length}`,
              name: uname,
              coreTraits: '',
              speechStyle: '',
              currentState: String(u.currentState || '').trim(),
              relationships: String(u.relationships || '').trim(),
            });
          }
        }
        updateNovelField({ characterCards: nextCards });
      }

      setMemoryTab('ledger');
      showToast('已提炼本章事件账本、伏笔并同步更新角色状态卡');
    } catch (err: any) {
      showToast(`提炼失败：${err?.message || '模型返回格式异常'}`);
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
      novel.theme ? `\n> 主旨：${novel.theme}\n` : '',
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
  const currentStyleLabel = STYLE_PRESETS.find((s) => s.id === params.styleId)?.label || '白描冷峻';
  const isLongChapterGoal = params.targetWords >= 4000;

  return (
    <div className={`write-shell ${sidebarCollapsed ? 'is-sidebar-collapsed' : ''}`}>
      {mobileSidebarOpen && (
        <div
          className="inspector-backdrop"
          onClick={() => setMobileSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Left Clean Sidebar: Chapters + 4-Layer Novel Memory */}
      <aside className={`sidebar ${mobileSidebarOpen ? 'is-mobile-open' : ''}`} aria-label="章节与四层记忆设定">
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

          {/* 4-Layer Story Memory */}
          <div className="side-section">
            <div className="side-head">
              <h2 className="side-title">四层长篇记忆</h2>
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

              <div className="segmented" style={{ marginBottom: 10 }}>
                <button
                  type="button"
                  className={`segmented-item ${memoryTab === 'theme' ? 'is-active' : ''}`}
                  onClick={() => setMemoryTab('theme')}
                >
                  主旨
                </button>
                <button
                  type="button"
                  className={`segmented-item ${memoryTab === 'chars' ? 'is-active' : ''}`}
                  onClick={() => setMemoryTab('chars')}
                >
                  角色({novel.characterCards?.length || 0})
                </button>
                <button
                  type="button"
                  className={`segmented-item ${memoryTab === 'ledger' ? 'is-active' : ''}`}
                  onClick={() => setMemoryTab('ledger')}
                >
                  账本
                </button>
              </div>

              {memoryTab === 'theme' && (
                <div className="form-stack">
                  <div className="field-group">
                    <label className="field-label" htmlFor="bible-theme">
                      全书主旨与不可违背底线（每次置顶）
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

              {memoryTab === 'ledger' && (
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
                {charCount > 0 && (
                  <span className="tabular">
                    {isLongChapterGoal ? `${charCount} / ${params.targetWords} 字` : `${charCount} 字`}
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
                  {activeChapter.thinking
                    ? '已完成叙事构思，即将落笔正文…'
                    : `正在调用 ${currentModelDisplay.label}…`}
                </span>
              </div>
            ) : (
              <section className="empty-state">
                <p className="empty-desc">
                  写长篇（每章 6000–8000 字）建议先在左侧填好「主旨」和「角色卡」，按 1800–2500 字/场分 3–4 次续写，写完本章点一次「归档本章记忆」同步账本与角色动态。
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
                  <button type="button" className="btn" onClick={() => handleGenerate('continue')}>
                    <Sparkle size={14} />
                    顺接下一场
                  </button>
                  <button
                    type="button"
                    className="btn btn--ghost"
                    onClick={() => handleGenerate('write')}
                  >
                    重写本章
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
                    onClick={handleExtractChapterMemory}
                    disabled={isSummarizing}
                  >
                    <BookOpenText size={14} />
                    {isSummarizing ? '提炼账本中…' : '归档本章记忆'}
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
                  ? '输入下一场戏的剧情走向，点击续写（⌘/Ctrl + Enter）；留空将顺接当前文风继续写…'
                  : '输入本场剧情细纲、冲突推进与出场人物提示…（⌘/Ctrl + Enter 开始生成）'
              }
              disabled={isStreaming}
            />

            {isLongChapterGoal && (
              <div className="scene-hint-bar">
                长章模式（目标 {params.targetWords} 字）：每次点击自动按 1800–2500 字/场稳步推进，避免单次狂吐失焦；已写 {charCount} 字。
              </div>
            )}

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
                              <span className="tabular">
                                {w} 字{w >= 6000 ? '（分场）' : ''}
                              </span>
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
                    <span>{hasDraft ? '续写下一场' : '生成'}</span>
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
              <span className="side-title">长篇记忆开关</span>
              <label className="bible-toggle" style={{ padding: '4px 2px' }}>
                <span>自动衔接上章末尾 2000 字</span>
                <input
                  type="checkbox"
                  checked={params.includePrevEnding}
                  onChange={(e) =>
                    setParams((p) => ({ ...p, includePrevEnding: e.target.checked }))
                  }
                />
              </label>
              <label className="bible-toggle" style={{ padding: '4px 2px' }}>
                <span>跨章历史原文片段召回</span>
                <input
                  type="checkbox"
                  checked={params.enableMemoryRetrieval}
                  onChange={(e) =>
                    setParams((p) => ({ ...p, enableMemoryRetrieval: e.target.checked }))
                  }
                />
              </label>
            </div>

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
                        {snap.styleLabel} · {snap.charCount} 字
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
