import { inspectProse } from './proseQuality.ts';
import type { TrainingConfig } from '../types.ts';
import { styleRewriteRequest } from './writingFlow.ts';

// Accept the old labelled textarea, including copies of an existing user message.
const draftLabel = /(?:【(?:待文风改写的剧情逻辑初稿|剧情逻辑初稿|待改写初稿|待改写草稿|压缩剧情逻辑草稿)】|(?:^|\n)压缩剧情逻辑草稿)[：:]?/;
const outlineLabel = /【(?:本场剧情细纲与指令|剧情细纲)】/;

function rewriteRow(row: Record<string, unknown>) {
  const budget = row.sftBudget as {task?: string} | undefined;
  return budget?.task === 'rewrite' || (Array.isArray(row.messages) && row.messages.some(
    m => m?.role === 'user' && draftLabel.test(String(m.content))
  ));
}

/** The form previews and the controller freezes the same request at submission. */
export function trainingProbe(cfg: Partial<TrainingConfig>, preview: Record<string, unknown>[], rawText: boolean) {
  const sft = cfg.trainMethod === 'sft_lora' || (cfg.trainMethod === 'full_ft' &&
    cfg.trainMode !== 'cpt' && !(rawText && (cfg.trainMode || 'auto') === 'auto'));
  const input = String(cfg.samplePrompt || '').trim();
  const label = draftLabel.exec(input);
  const auto = cfg.probeMode == null || cfg.probeMode === 'auto';
  if (!sft || (auto && !label && outlineLabel.test(input))) return {sft, mode:'legacy'} as const;
  if (cfg.probeMode === 'creative' || (auto && !label && !preview.some(rewriteRow))) {
    return {sft, mode:'creative'} as const;
  }
  const header = label ? input.slice(0, label.index) : '';
  const plainDraft = label ? input.slice(label.index + label[0].length).trim() : input;
  const previous = header.match(/【上一段已定稿末尾[^】]*】\s*([\s\S]*?)(?=\n\s*【|$)/)?.[1];
  const pov = header.match(/【叙事人称】\s*(第[一二三]人称)/)?.[1];
  const goal = header.match(/约\s*(\d+)\s*字/)?.[1];
  const targetChars = cfg.probeTarget ?? Number(goal || 450);
  const error = input && !plainDraft ? '请在初稿标签后填写这一段的剧情。'
    : !Number.isSafeInteger(targetChars) || targetChars < 1 ? '本段目标字数须为正整数。' : '';
  const request = styleRewriteRequest({
    plainDraft, prevStyledTail: String(cfg.probeTail ?? previous ?? '').trimEnd().slice(-160),
    narrativePov: String(cfg.probePov || pov || ''), styleNote: String(cfg.probeStyle || ''),
    targetChars, sceneEnd: cfg.probeSceneEnd ?? true,
  });
  return {sft, mode:'rewrite', error, targetChars, request} as const;
}

// Freeze two additional, independent tasks. The user's probe stays unchanged.
export function rewriteSuite(cfg: Partial<TrainingConfig>) {
  const seed = Number(cfg.seed ?? 42);
  const common = {styleNote: cfg.probeStyle || '', narrativePov: '第三人称'};
  const seeds = [seed, (seed + 95) >>> 0];
  const examples = [
    {name:'水库', ...styleRewriteRequest({...common, targetChars:400, sceneEnd:true,
      prevStyledTail:'值班室的窗户结了霜。方远用袖口蹭开巴掌大的一块，山路上，巡检车的尾灯刚从最后一个弯道消失。',
      plainDraft:'凌晨四点，周宁到上游巡检。她发现水库的两支水位计相差八厘米，立刻通知调度员方远。方远主张开闸，周宁要求先用标尺复核。周宁读出标尺后，确认靠岸那支水位计偏高八厘米。方远决定暂缓开闸，并在调度记录上签字。停在方远签字这一动作。'})},
    {name:'隔离舱', ...styleRewriteRequest({...common, targetChars:400, sceneEnd:true,
      plainDraft:'月球背面的隔离舱只剩九分钟供氧。隔着玻璃，舱外的许遥说可以立刻开门，舱内的韩峥反对，追问取样结果。许遥承认样本有污染，却坚持那是仪器误报。韩峥问她能不能拿全站的人冒险。许遥沉默，改口说可以从备用管道送气。韩峥让她先切断回风。许遥照做，报出回风阀已关闭。韩峥这才打开进气阀。两人来回对话，停在进气阀打开，舱门始终关闭。'})},
  ];
  // Additional cases are independent. Never carry over an unrelated tail or
  // point of view from the main prompt. A labelled input can supply its own.
  const cases = examples.map((example,i)=>{
    const samplePrompt = cfg.probeExtras?.[i]?.trim();
    if (!samplePrompt) return example;
    const probe = trainingProbe({samplePrompt,trainMethod:'sft_lora',probeMode:'rewrite',
      probeStyle:cfg.probeStyle,probeTarget:cfg.probeTarget,probeSceneEnd:cfg.probeSceneEnd},[],false);
    if (probe.mode!=='rewrite' || probe.error) throw new Error('请检查复测题 '+(i+1)+' 的剧情初稿和目标字数');
    return {name:'自定题'+(i+1),...probe.request};
  });
  return {seeds,cases};
}

export function checkProbe(prompt: string, output: string, variant = '') {
  const draft = prompt.split('【待文风改写的剧情逻辑初稿】').at(-1) || prompt;
  const prev = prompt.match(/【上一段已定稿末尾[^】]*】\s*([\s\S]*?)\n\s*【/)?.[1] || '';
  const {missing: _quantities, ...q} = inspectProse(draft, output, prev);
  q.alerts=q.alerts.map(a=>a.replace(/^照搬输入 /,'与题干连续重合 '));
  if (variant.includes('长度上限')) q.alerts.push('达到生成上限');
  if (variant.includes('循环中止')) q.alerts.push('检测到循环，已提前停止');
  return q;
}
