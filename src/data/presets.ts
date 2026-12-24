import type { StylePreset, SamplePrompt, StoryBible, Chapter } from '../types';

export const STYLE_PRESETS: StylePreset[] = [
  {
    id: 'minimal-cold',
    label: '白描冷峻',
    shortDesc: '克制精准，靠动作与景物立意',
    instruction:
      '文风要求：白描冷峻、语言克制精准。少用空洞形容词与直白心理独白，多用具体的动作、器物、光影和潜台词推进情绪与张力。',
  },
  {
    id: 'classic-literary',
    label: '古风雅致',
    shortDesc: '清雅留白，章句有金石气',
    instruction:
      '文风要求：古风清雅，句式疏密有致，保留古典白话的韵律与留白感，忌生硬堆砌辞藻与网络流行语。',
  },
  {
    id: 'suspense-noir',
    label: '悬疑幽微',
    shortDesc: '细节埋伏，氛围层层收紧',
    instruction:
      '文风要求：悬疑幽微，注重环境压迫感与信息差控制，通过异常细节与对话停顿埋设伏笔，结尾留有钩子。',
  },
  {
    id: 'poetic-lyrical',
    label: '诗意沉郁',
    shortDesc: '意象绵密，具北欧寓言质感',
    instruction:
      '文风要求：诗意沉郁，善用冷色调意象与长短句交错，赋予日常场景命运感与史诗余韵，同时保持叙事清晰推进。',
  },
  {
    id: 'webnovel-brisk',
    label: '节奏明快',
    shortDesc: '强冲突高推进，画面感利落',
    instruction:
      '文风要求：节奏明快、冲突清晰，对话利落有锋芒，减少冗长铺垫，每一段都推动情节或人物关系发生实质变化。',
  },
  {
    id: 'custom',
    label: '自定义文风',
    shortDesc: '由你指定独特腔调',
    instruction: '',
  },
];

export const TARGET_WORD_OPTIONS = [500, 1000, 1500, 2500];

export const RESERVED_LORA_SLOTS = [
  {
    id: 'bragi-novel-lora',
    displayName: 'Bragi · 淬炼 LoRA',
    badge: 'LoRA 预留',
    description: '待完成小说语料 LoRA 微调后，通过 vLLM --enable-lora 热挂载即可切换对比。',
    kind: 'lora' as const,
  },
];

export const SAMPLE_PROMPTS: SamplePrompt[] = [
  {
    id: 'fog-harbor',
    genre: '海港悬疑',
    chapterTitle: '雾港旧灯',
    worldSetting: '1994年冬，北方衰落的工业雾港“北石埠”。老灯塔已停用七年，城里流传着一艘沉船仍会在大雾夜鸣笛的旧闻。',
    characters: '林屿：三十岁，前水文站绘图员，寡言细心，右掌留有旧烫伤。\n周伯：老修船棚守棚人，知晓八七年沉船隐情。',
    recap: '林屿受托整理亡父遗物，在泛黄的航海日志夹层里，摸出一张写有自己姓名、却签发于他出生前两年的船票存根。',
    prompt:
      '写林屿在深夜大雾中推开北岸旧修船棚的木门，向正在刮桐油的周伯出示那张异常的船票存根。两人对话克制试探，周伯没有直接回答，而是指向棚外正在异常上涨的寒潮。',
    styleId: 'minimal-cold',
  },
  {
    id: 'nordic-saga',
    genre: '冷峻奇幻',
    chapterTitle: '灰烬颂诗',
    worldSetting: '永冬临近的北境峡湾“霜骨城”，古老的吟游诗人们用刻在桦木板上的诗句维系王国边界的誓约。',
    characters: '埃里克：年轻的抄诗学徒，能听见木板裂纹中的旧声。\n希尔德：失明的女长老，掌管王室最后三块无字碑。',
    recap: '昨夜城外冰湖裂开一道黑缝，守城火盆无风自熄，王廷传令要求在黎明前续完百年前中断的《霜誓诗》。',
    prompt:
      '写埃里克提着铜灯走进空荡的碑廊，向失明的希尔德长老汇报冰湖裂开的异象，长老让他亲手触摸那块尚带余温的断碑，引出先王刻意删去的那一行诗句。',
    styleId: 'poetic-lyrical',
  },
  {
    id: 'rainy-bookshop',
    genre: '都市志怪',
    chapterTitle: '旧书借阅卡',
    worldSetting: '南方连绵梅雨季的老城区巷尾，一家只在午夜亮灯的旧书店“拾遗斋”，书页间常夹着无法查证来历的借阅记录。',
    characters: '沈砚：古籍修复师，对纸张年份极其敏感。\n店主阿迟：总穿着浅灰长衫，说话慢半拍。',
    recap: '沈砚避雨闯入拾遗斋，从顶层书架抽出一本民国排印的冷门志怪集，翻开扉页却掉出一张印着自己亲笔签名的借书卡。',
    prompt:
      '写沈砚盯着借书卡上比自己出生早三十年的归还日期，质问柜台后擦拭眼镜的阿迟。写出雨水拍窗的窒闷感，以及阿迟打开账本时浮现的第二个熟悉名字。',
    styleId: 'suspense-noir',
  },
];

export const DEFAULT_STORY_BIBLE: StoryBible = {
  bookTitle: '未命名长篇',
  worldSetting: '',
  characters: '',
  recap: '',
  injectIntoPrompt: true,
};

export function createInitialChapter(number = 1): Chapter {
  return {
    id: `chap-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    number,
    title: `第${number}章`,
    prompt: '',
    content: '',
    thinking: '',
    modelId: 'Qwen/Qwen3-8B',
    modelLabel: 'Bragi · 原典',
    styleId: 'minimal-cold',
    styleLabel: '白描冷峻',
    targetWords: 1000,
    thinkingEnabled: true,
    updatedAt: Date.now(),
    tokensPerSec: null,
    durationSec: null,
    snapshots: [],
  };
}
