export type ThemeMode = 'light' | 'dark';

export interface DiscoveredModel {
  id: string;
  ownedBy: string;
  parent: string | null;
  maxModelLen: number | null;
}

export interface ModelOption {
  id: string;
  displayName: string;
  badge: string;
  description: string;
  kind: 'base' | 'lora';
  status: 'online' | 'reserved' | 'offline';
  maxModelLen?: number | null;
}

export interface ColabStatusMeta {
  session: string | null;
  hardware: string | null;
  endpoint: string | null;
  statusText: string | null;
}

export interface HealthResponse {
  connected: boolean;
  latencyMs: number;
  apiBaseUrl: string;
  models: DiscoveredModel[];
  colab: ColabStatusMeta;
  error: string | null;
}

export interface StoryBible {
  bookTitle: string;
  worldSetting: string;
  characters: string;
  recap: string;
  injectIntoPrompt: boolean;
}

export interface DraftSnapshot {
  id: string;
  createdAt: number;
  modelId: string;
  modelLabel: string;
  styleLabel: string;
  prompt: string;
  content: string;
  thinking: string;
  thinkingEnabled: boolean;
  charCount: number;
  tokensPerSec: number | null;
  durationSec: number | null;
}

export interface Chapter {
  id: string;
  number: number;
  title: string;
  prompt: string;
  content: string;
  thinking: string;
  modelId: string;
  modelLabel: string;
  styleId: string;
  styleLabel: string;
  targetWords: number;
  thinkingEnabled: boolean;
  updatedAt: number;
  tokensPerSec: number | null;
  durationSec: number | null;
  snapshots: DraftSnapshot[];
}

export interface WritingParams {
  styleId: string;
  customStyle: string;
  targetWords: number;
  enableThinking: boolean;
  temperature: number;
  topP: number;
  repetitionPenalty: number;
  includePrevEnding: boolean;
}

export interface StylePreset {
  id: string;
  label: string;
  shortDesc: string;
  instruction: string;
}

export interface SamplePrompt {
  id: string;
  genre: string;
  chapterTitle: string;
  worldSetting: string;
  characters: string;
  recap: string;
  prompt: string;
  styleId: string;
}
