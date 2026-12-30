import { inspectProse, proseChars } from './proseQuality.ts';
import { stripSeamOverlap } from './writingFlow.ts';
import type { ChatMsg } from './writingFlow.ts';

type Completion = {content: string; finishReason: string};
type SegmentOptions<T extends Completion> = {
  messages: ChatMsg[];
  signal: AbortSignal;
  previous: string;
  target: number;
  // Only a rewrite has a draft. A user may explicitly request a quotation in direct mode.
  draft?: string;
  request: (messages: ChatMsg[], preview: (content: string) => void) => Promise<T>;
  preview?: (content: string) => void;
  rejected?: (reason: string, attempt: number) => void;
  maxAttempts?: number;
  repair?: (prose: string, reason: string) => Promise<string>;
  // Rebuild only the rewrite request. Keep the accepted tail for validation.
  withoutTail?: (outline: string) => ChatMsg[];
  redraft?: () => Promise<{messages: ChatMsg[]; draft: string}>;
};

export class RejectedProseError extends Error {
  constructor(reasons: string[]) {
    super('本段未通过复核，已保留此前正文。' + [...new Set(reasons)].join('，'));
    this.name = 'RejectedProseError';
  }
}

// Retain the original first-pass template. A retry sees the *same* accepted
// prefix, never the rejected prose or an instruction to continue its ending.
export function withRevision(messages: ChatMsg[], instruction: string): ChatMsg[] {
  if (!instruction) return messages;
  if (messages[0]?.role !== 'system') return [{role:'system',content:instruction}, ...messages];
  return [{...messages[0], content: messages[0].content + '\n' + instruction}, ...messages.slice(1)];
}

export function assertProseResponse(prose: string) {
  if (!prose.trim() || /<\|im_|<\/?think>|^\s*(?:\x60{3}|#|[{[]|【(?:段落?|场景|第.{1,6}幕)|(?:以下是|这是)?(?:修订|修改|改写)后的?(?:本幕|完整|小说)*正文[：:])/imu.test(prose)) {
    throw new Error('修订输出包含格式标记或正文以外的内容');
  }
  return prose;
}

export async function writeSegment<T extends Completion>(opts: SegmentOptions<T>) {
  const {draft = '', signal, previous, target} = opts;
  const failures: string[] = [];
  let minReplacement = 0;
  let compressed: {messages: ChatMsg[]; draft:string} | undefined;
  let compressOnRetry = false, omitTail = false;
  const drafts = new Set([draft]);
  let best: {result: T; reason: string; cost: number} | undefined;
  const attempts = opts.maxAttempts ?? 3;
  for (let attempt = 0; attempt < attempts; attempt++) {
    signal.throwIfAborted();
    const instruction = attempt === 0 ? '' : [
      '重写这一段。上一稿未采用，原因是' + failures.at(-1) + '。',
      attempt === 1 ? '从前文之后的新动作起笔，改用自己的句子，每次对话都推进下一步。'
        : '用现场动作和人物反应推动事件，省去复述和来回确认，不概述提纲。',
      '按原要求写到指定动作，保留事实、人物和数字，不另编结局。',
    ].join('');
    // If a complete outline was copied, resampling the same prompt often
    // copies it verbatim again. Reuse one compressed outline for both retries.
    if (opts.redraft && !compressed && (attempt === 2 || (attempt === 1 && compressOnRetry))) {
      compressed = await opts.redraft();
    }
    const input = compressed || {messages:opts.messages, draft};
    drafts.add(input.draft);
    signal.throwIfAborted();
    let shown = 0, hidden = false;
    const preview = (raw: string) => {
      if (!opts.preview || signal.aborted || hidden || raw.length < shown + 20) return;
      shown = raw.length;
      const current = stripSeamOverlap(previous, raw);
      const q = inspectProse(input.draft, current.slice(-600), previous.slice(-350));
      hidden = q.loop || q.copied;
      opts.preview(hidden ? '' : current);
    };
    // A verbatim passage copied into the middle cannot be removed safely.
    // On a seam failure only, omit the stylistic example on the next request.
    const request = omitTail && opts.withoutTail ? opts.withoutTail(input.draft) : input.messages;
    const completion = await opts.request(withRevision(request, instruction), preview);
    signal.throwIfAborted();
    const content = stripSeamOverlap(previous, completion.content).trim();
    const score = inspectProse(draft, content, previous);
    const reasons = score.alerts.slice();
    if (input.draft !== draft && inspectProse(input.draft, content).copied) reasons.push('照搬简化提纲');
    if (score.chars < minReplacement) reasons.push('替代稿过短，仅 ' + score.chars + ' 字');
    if (!reasons.length) return {completion: {...completion, content}, score, attempts: attempt + 1};
    if (attempt === 0) {
      minReplacement = Math.floor(Math.min(proseChars(content), target) * 0.5);
    }
    omitTail ||= score.seam >= 16;
    compressOnRetry = score.copied || (!opts.withoutTail && score.seam >= 20);
    if (opts.repair && completion.finishReason === 'stop' && score.chars >= Math.max(1, minReplacement)) {
      const copied = score.copied || (input.draft !== draft && inspectProse(input.draft,content).copied);
      const cost = (copied ? 1000 : 0) + Math.max(score.copy,score.seam,score.repeat) + Math.abs(score.chars-target)*0.05;
      const location = copied ? (score.copied ? score.overlap : inspectProse(input.draft,content).overlap) : '';
      const reason = reasons.join('，') + (score.example ? '。删除重复对白“'+score.example+'”' : '') + (location ? '。需另写的连续照抄部分起始于“'+location.slice(0,24)+'”' : '');
      if (!best || cost < best.cost) best = {result:{...completion,content},reason,cost};
    }
    failures.push(reasons.join('，'));
    opts.preview?.('');
    opts.rejected?.(failures.at(-1)!, attempt + 1);
  }
  // The two-stage writer already sends the scene to the editor. Allow one
  // local revision of a completed candidate, subject to the same checks.
  if (opts.repair && best) {
    signal.throwIfAborted();
    const revised = assertProseResponse(await opts.repair(best.result.content, best.reason));
    signal.throwIfAborted();
    const content = stripSeamOverlap(previous, revised).trim();
    const score = inspectProse(draft, content, previous);
    const reasons = score.alerts.slice();
    if ([...drafts].some(s => s && s !== draft && inspectProse(s, content).copied)) reasons.push('照搬简化提纲');
    if (score.chars < Math.max(minReplacement, Math.min(target, proseChars(best.result.content))*0.7) ||
        score.chars > Math.max(target, proseChars(best.result.content))*1.6) reasons.push('修订篇幅变化过大');
    if (!reasons.length) return {completion:{...best.result,content}, score, attempts, repaired:true};
    failures.push('编辑修订未通过，' + reasons.join('，'));
    opts.rejected?.(failures.at(-1)!,attempts+1);
  }
  throw new RejectedProseError(failures);
}
