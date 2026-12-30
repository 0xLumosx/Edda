export interface StreamChatParams {
  model: string;
  messages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }>;
  seed?: number;
  temperature: number;
  topP: number;
  topK?: number;
  minP?: number;
  repetitionPenalty: number;
  presencePenalty?: number;
  dryMultiplier?: number;
  loraScale?: number;
  maxTokens: number;
  enableThinking: boolean;
  signal: AbortSignal;
  onDelta: (update: { content: string; thinking: string; tokenCount: number }) => void;
}

/**
 * Streams OpenAI-compatible SSE chunks from /api/chat/stream and cleanly splits
 * Qwen3 thinking traces whether returned via `reasoning_content` or inline `<think>...</think>`.
 */
export type StreamFinishReason = 'stop' | 'length' | 'abort' | 'incomplete' | string;

export async function streamNovelCompletion(params: StreamChatParams, request: typeof fetch = fetch): Promise<{
  content: string;
  thinking: string;
  tokenCount: number;
  durationSec: number;
  tokensPerSec: number | null;
  finishReason: StreamFinishReason;
  effectiveLoraScale?: number;
}> {
  const startedAt = performance.now();

  const response = await request('/api/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: params.model,
      messages: params.messages,
      temperature: params.temperature,
      seed: params.seed,
      top_p: params.topP,
      top_k: params.topK ?? 0,
      min_p: params.minP ?? 0.06,
      repetition_penalty: params.repetitionPenalty,
      presence_penalty: params.presencePenalty ?? 0.15,
      dry_multiplier: params.dryMultiplier ?? 0.8,
      lora_scale: params.loraScale ?? 1.0,
      max_tokens: params.maxTokens,
      enable_thinking: params.enableThinking,
    }),
    signal: params.signal,
  });

  if (!response.ok) {
    let message = `请求失败 (HTTP ${response.status})`;
    let errData: any = null;
    try {
      const errJson = await response.json();
      errData = errJson;
      if (errJson?.error) message = errJson.error;
    } catch {
      const txt = await response.text().catch(() => '');
      if (txt) message = txt.slice(0, 240);
    }
    const err: any = new Error(message);
    err.status = response.status;
    err.code = errData?.code;
    err.data = errData;
    throw err;
  }

  if (!response.body) {
    throw new Error('响应未包含流式数据体');
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');

  let buffer = '';
  let rawContent = '';
  let separateReasoning = '';
  let tokenCount = 0;
  let backendCompletionTokens = 0;
  let finishReason: StreamFinishReason = '';
  let effectiveLoraScale: number | undefined = undefined;
  let sawDoneMarker = false;

  const splitInlineThink = (raw: string): { thinking: string; content: string } => {
    const startTag = '<think>';
    const endTag = '</think>';
    const startIdx = raw.indexOf(startTag);
    if (startIdx === -1) {
      return { thinking: '', content: raw };
    }
    const endIdx = raw.indexOf(endTag, startIdx + startTag.length);
    if (endIdx === -1) {
      // Currently streaming inside <think>
      return {
        thinking: raw.slice(startIdx + startTag.length).trimStart(),
        content: raw.slice(0, startIdx).trim(),
      };
    }
    const before = raw.slice(0, startIdx);
    const inside = raw.slice(startIdx + startTag.length, endIdx).trim();
    const after = raw.slice(endIdx + endTag.length).replace(/^\s*\n+/, '');
    return {
      thinking: inside,
      content: (before + after).trimStart(),
    };
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line || !line.startsWith('data:')) continue;
      const dataStr = line.slice(5).trim();
      if (dataStr === '[DONE]') {
        sawDoneMarker = true;
        continue;
      }

      let parsed: any;
      try {
        parsed = JSON.parse(dataStr);
      } catch {
        continue;
      }

      if (parsed?.error) {
        throw new Error(typeof parsed.error === 'string' ? parsed.error : parsed.error.message || '流式推理中断');
      }

      if (typeof parsed?.usage?.completion_tokens === 'number' && parsed.usage.completion_tokens > 0) {
        backendCompletionTokens = parsed.usage.completion_tokens;
      }
      if (typeof parsed?.edda_meta?.effectiveLoraScale === 'number') {
        effectiveLoraScale = parsed.edda_meta.effectiveLoraScale;
      }
      const choice = parsed?.choices?.[0];
      if (typeof choice?.finish_reason === 'string' && choice.finish_reason) {
        finishReason = choice.finish_reason;
      }
      const delta = choice?.delta;
      if (!delta) continue;

      let changed = false;
      if (typeof delta.reasoning_content === 'string' && delta.reasoning_content.length > 0) {
        separateReasoning += delta.reasoning_content;
        tokenCount += 1;
        changed = true;
      } else if (typeof delta.reasoning === 'string' && delta.reasoning.length > 0) {
        separateReasoning += delta.reasoning;
        tokenCount += 1;
        changed = true;
      }

      if (typeof delta.content === 'string' && delta.content.length > 0) {
        rawContent += delta.content;
        tokenCount += 1;
        changed = true;
      }

      if (changed) {
        const inline = splitInlineThink(rawContent);
        const mergedThinking = separateReasoning
          ? separateReasoning + (inline.thinking ? `\n${inline.thinking}` : '')
          : inline.thinking;
        params.onDelta({
          content: inline.content,
          thinking: mergedThinking,
          tokenCount,
        });
      }
    }
  }

  const finalInline = splitInlineThink(rawContent);
  const finalThinking = separateReasoning
    ? separateReasoning + (finalInline.thinking ? `\n${finalInline.thinking}` : '')
    : finalInline.thinking;
  const durationSec = Math.max(0.1, (performance.now() - startedAt) / 1000);
  const effectiveTokens = backendCompletionTokens > 0 ? backendCompletionTokens : tokenCount;
  const tokensPerSec = effectiveTokens > 0 ? Number((effectiveTokens / durationSec).toFixed(1)) : null;
  const resolvedFinishReason: StreamFinishReason =
    finishReason || (sawDoneMarker ? 'stop' : params.signal.aborted ? 'abort' : 'incomplete');

  return {
    content: finalInline.content,
    thinking: finalThinking,
    tokenCount: effectiveTokens,
    durationSec: Number(durationSec.toFixed(1)),
    tokensPerSec,
    finishReason: resolvedFinishReason,
    effectiveLoraScale,
  };
}
