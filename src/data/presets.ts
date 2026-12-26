import type { SamplePrompt, StylePreset, TrainingConfig } from '../types';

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
    shortDesc: '意象绵密，具冷冽寓言质感',
    instruction:
      '文风要求：诗意沉郁，善用冷色调意象与长短句交错，赋予日常场景命运感与余韵，同时保持叙事清晰推进。',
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

export const SAMPLE_PROMPTS: SamplePrompt[] = [
  {
    id: 'fog-harbor',
    genre: '海港悬疑',
    chapterTitle: '雾港旧灯',
    worldSetting:
      '1994年冬，北方衰落的工业雾港“北石埠”。老灯塔已停用七年，城里流传着一艘沉船仍会在大雾夜鸣笛的旧闻。',
    characters:
      '林屿：三十岁，前水文站绘图员，寡言细心，右掌留有旧烫伤。\n周伯：老修船棚守棚人，知晓八七年沉船隐情。',
    recap:
      '林屿受托整理亡父遗物，在泛黄的航海日志夹层里，摸出一张写有自己姓名、却签发于他出生前两年的船票存根。',
    prompt:
      '写林屿在深夜大雾中推开北岸旧修船棚的木门，向正在刮桐油的周伯出示那张异常的船票存根。两人对话克制试探，周伯没有直接回答，而是指向棚外正在异常上涨的寒潮。',
    styleId: 'minimal-cold',
  },
  {
    id: 'nordic-saga',
    genre: '冷峻奇幻',
    chapterTitle: '灰烬颂诗',
    worldSetting:
      '永冬临近的北境峡湾“霜骨城”，古老的吟游诗人们用刻在桦木板上的诗句维系王国边界的誓约。',
    characters:
      '埃里克：年轻的抄诗学徒，能听见木板裂纹中的旧声。\n希尔德：失明的女长老，掌管王室最后三块无字碑。',
    recap:
      '昨夜城外冰湖裂开一道黑缝，守城火盆无风自熄，王廷传令要求在黎明前续完百年前中断的《霜誓诗》。',
    prompt:
      '写埃里克提着铜灯走进空荡的碑廊，向失明的希尔德长老汇报冰湖裂开的异象，长老让他亲手触摸那块尚带余温的断碑，引出先王刻意删去的那一行诗句。',
    styleId: 'poetic-lyrical',
  },
  {
    id: 'rainy-bookshop',
    genre: '都市志怪',
    chapterTitle: '旧书借阅卡',
    worldSetting:
      '南方连绵梅雨季的老城区巷尾，一家只在午夜亮灯的旧书店“拾遗斋”，书页间常夹着无法查证来历的借阅记录。',
    characters:
      '沈砚：古籍修复师，对纸张年份极其敏感。\n店主阿迟：总穿着浅灰长衫，说话慢半拍。',
    recap:
      '沈砚避雨闯入拾遗斋，从顶层书架抽出一本民国排印的冷门志怪集，翻开扉页却掉出一张印着自己亲笔签名的借书卡。',
    prompt:
      '写沈砚盯着借书卡上比自己出生早三十年的归还日期，质问柜台后擦拭眼镜的阿迟。写出雨水拍窗的窒闷感，以及阿迟打开账本时浮现的第二个熟悉名字。',
    styleId: 'suspense-noir',
  },
];

export const DEFAULT_TRAINING_CONFIG: TrainingConfig = {
  trainMode: 'auto',
  precision: '4bit',
  loraR: 16,
  loraAlpha: 32,
  loraDropout: 0.05,
  targetModules: 'all-linear',
  useRslora: false,
  useDora: false,
  epochs: 3,
  maxSteps: -1,
  batchSize: 1,
  gradAccum: 8,
  cutoffLen: 1536,
  learningRate: 2e-4,
  lrScheduler: 'cosine',
  warmupRatio: 0.05,
  weightDecay: 0.01,
  optim: 'paged_adamw_8bit',
  seed: 42,
  gradientCheckpoint: true,
  packing: false,
  qwen3Thinking: false,
  valSize: 0.1,
  evalSteps: 10,
  saveSteps: 50,
  loggingSteps: 1,
  samplePrompt: '深夜的北方雾港码头，潮水正慢慢漫过旧铁轨。写林屿推开修船棚木门时的场景与人物心理。',
  sampleSteps: 10,
};

export interface GpuTrainingPreset {
  id: string;
  label: string;
  meta: string;
  patch: Partial<TrainingConfig>;
}

export const GPU_TRAINING_PRESETS: GpuTrainingPreset[] = [
  {
    id: 't4-qlora',
    label: 'T4 15GB · QLoRA',
    meta: '4-bit NF4 · len 1024 · bs 1×8',
    patch: {
      precision: '4bit',
      loraR: 16,
      loraAlpha: 32,
      targetModules: 'all-linear',
      batchSize: 1,
      gradAccum: 8,
      cutoffLen: 1024,
      optim: 'paged_adamw_8bit',
      gradientCheckpoint: true,
      maxSteps: -1,
      epochs: 3,
    },
  },
  {
    id: 'l4-qlora',
    label: 'L4 24GB · 标准微调',
    meta: '4-bit NF4 · len 2048 · bs 2×8',
    patch: {
      precision: '4bit',
      loraR: 32,
      loraAlpha: 64,
      targetModules: 'all-linear',
      batchSize: 2,
      gradAccum: 8,
      cutoffLen: 2048,
      optim: 'paged_adamw_8bit',
      gradientCheckpoint: true,
      maxSteps: -1,
      epochs: 3,
    },
  },
  {
    id: 'a100-bf16',
    label: 'A100 40GB+ · BF16 LoRA',
    meta: '全精度 BF16 · len 4096 · r=32',
    patch: {
      precision: 'bf16',
      loraR: 32,
      loraAlpha: 64,
      targetModules: 'all-linear',
      batchSize: 2,
      gradAccum: 8,
      cutoffLen: 4096,
      optim: 'adamw_torch',
      gradientCheckpoint: true,
      maxSteps: -1,
      epochs: 3,
    },
  },
  {
    id: 'quick-smoke',
    label: '快速验通 · 6 步试跑',
    meta: '4-bit · attn-only · max_steps=6',
    patch: {
      precision: '4bit',
      loraR: 8,
      loraAlpha: 16,
      targetModules: 'q_proj,k_proj,v_proj,o_proj',
      batchSize: 1,
      gradAccum: 2,
      cutoffLen: 512,
      optim: 'paged_adamw_8bit',
      gradientCheckpoint: true,
      maxSteps: 6,
      loggingSteps: 1,
      valSize: 0.15,
      evalSteps: 3,
      sampleSteps: 3,
    },
  },
];

// Built-in clean Chinese literary SFT sample dataset (12 records) for instant end-to-end testing
export const SAMPLE_NOVEL_JSONL = [
  {
    instruction: '以白描冷峻的文风，描写冬夜雾港旧修船棚外潮水上涨的场景。',
    input: '主角林屿手里攥着一张泛黄的旧船票。',
    output:
      '铁皮门被海风顶得轻晃，门缝里漏出一线暗黄的钨丝灯光。林屿停在木栈道尽头，鞋底沾满带冰碴的煤渣。岸下的潮水没有拍岸声，只是一寸一寸往生锈的滑轨上漫，像一块冰冷的灰布缓缓盖住码头。他把那张发脆的船票折进大衣内袋，伸手推开了门。',
  },
  {
    instruction: '写一段克制的对话，守棚人周伯认出了船票，但不想把旧事说破。',
    input: '背景是桐油味很重的修船棚，炉火快熄了。',
    output:
      '周伯没抬头，手里那把钝刮刀还在旧船板上一下一下地推，木屑卷成细小的灰条落进脚边的铁盆。“八七年腊月的船，早沉在三号浮标外头了。”他把刮刀搁在长凳上，拿油布擦了擦指节，“你爹临走前没告诉你，别打听那晚开闸的人？”',
  },
  {
    instruction: '描写南方梅雨季深夜旧书店内的窒闷气氛与纸张气味。',
    input: '古籍修复师沈砚正在翻看一本民国石印本。',
    output:
      '窗玻璃上挂满细密的水珠，街灯透过水痕照进来，把柜台边那摞旧线装书染成一层发绿的潮色。空气里浮着霉斑、浆糊和陈年樟脑混在一起的气味。沈砚指腹滑过书脊，纸纤维绵软得近乎发脆，他翻开扉页时，一张铅印的借阅卡悄无声息地滑落到膝头。',
  },
  {
    instruction: '写主角发现借书卡上的签发日期比自己出生早三十年时的心理与动作细节。',
    input: '要求避免直白喊叫，用极小的身体反应表现震惊。',
    output:
      '沈砚的拇指顿在卡片边缘。蓝色圆珠笔写的姓名正是他的笔迹，连“砚”字最后一笔习惯性的微勾都分毫不差，可日期栏里盖着一枚褪色的紫色滚章：一九六四年五月十四日。雨声忽然变得很远，他把卡片翻过来又翻过去，背面空白处只有半枚淡茶渍。',
  },
  {
    instruction: '写北境峡湾霜骨城的黎明前夕，冰湖开裂的静谧压迫感。',
    input: '学徒埃里克正提着铜灯穿过空荡的石廊。',
    output:
      '黎明前的天色像淬过冷水的钝铁。风从峡湾口灌进长廊，吹得铜灯里的火苗贴着灯壁剧烈一伏。远处冰湖传来一声沉闷的脆响，仿佛巨兽在厚冰之下翻了个身，随即又归于死寂。埃里克停住脚，看见墙根的守城火盆里只剩一层灰白的冷炭。',
  },
  {
    instruction: '写失明的女长老希尔德让学徒触摸断碑时的对话与神态。',
    input: '文风要求诗意沉郁，有留白。',
    output:
      '希尔德没有转脸，她披在肩上的灰色羊毛斗篷落着一层细霜。“把手放上去，孩子。”她的声音低而稳，像雪压在松枝上，“眼睛常骗人，可石头记得火的温度。先王删掉的那一行不在墨迹里，在凿痕深处。”',
  },
  {
    instruction: '写深夜小火车站台候车室里两个陌生人的短暂试探。',
    input: '窗外下着冻雨，候车室只有一台滴答作响的旧挂钟。',
    output:
      '铁皮暖气片发出断续的咕噜声。坐在对面的男人把保温杯拧开又拧紧，始终没喝一口。“去北石埠的慢车，今年冬天已经停了两趟。”他目光落在林屿脚边的帆布包上，“包里装着经纬仪的人，很少在腊月里往海边走。”',
  },
  {
    instruction: '以白描手法描写清晨退潮后的礁石滩，带出沉船线索。',
    input: '强调冷色调与器物细节。',
    output:
      '大雾在七点钟略微抬高了一尺，露出底下黑褐色的礁石。退潮留下的水洼结着薄冰，风一吹就发出细碎的裂响。林屿蹲下身，从缠满海带的石缝里拔出半截黄铜铭牌，边角已被盐水蚀成锯齿状，上面残存的两个编号在灰光里格外清晰。',
  },
  {
    instruction: '描写旧书店店主阿迟翻开厚账本时的缓慢节奏与悬念。',
    input: '要求有悬疑幽微的质感，结尾留钩子。',
    output:
      '阿迟摘下老花镜，用袖口慢慢擦了一遍，才把柜台底下那本黑布面账本推到台灯下。纸页翻动时发出沙沙的干响，他在折角的那一页停住手指。“沈先生，这张卡不是头一回回到我店里。”他抬起眼，灯影落进他漆黑的瞳孔里，“上一次还书的人，也说自己从来没借过它。”',
  },
  {
    instruction: '写一段古风雅致的夜雪访友场景，忌堆砌辞藻。',
    input: '柴门未栓，院中一树老梅半覆残雪。',
    output:
      '夜雪初歇，石阶上只印着一行浅浅的木屐痕。我叩了两声柴门，无人应答，只听见檐下冰棱落进石缸的清响。推门而入时，炉上瓦罐仍冒着细白的热气，案头压着半张未写完的信笺，墨迹尚未干透。',
  },
  {
    instruction: '描写紧张对峙中人物借助倒茶动作拖延时间、掩饰情绪的细节。',
    input: '节奏明快，冲突暗藏。',
    output:
      '瓷壶倾斜，滚烫的茶汤沿着杯壁旋出一圈白沫。他倒得很慢，慢到对面那人的指节已在桌沿叩了三下。“账本可以给你。”茶水堪堪停在杯口一分处，他直起腕，壶嘴一滴未漏，“但在你走出这扇门之前，得先告诉我，码头上的货柜钥匙落在谁手里。”',
  },
  {
    instruction: '写长篇章节的收束段落，风雪渐大，人物带着未解之谜踏入夜色。',
    input: '保持克制余韵，不要做直白总结。',
    output:
      '修船棚的灯在身后熄灭了。海风裹着细雪斜斜地打在脸颊上，林屿竖起衣领，沿着被潮水浸湿的铁轨往城里走。雾气深处，不知哪个方向传来一声极轻的汽笛，短得像是错觉，却让掌心那道旧烫伤隐隐发紧。',
  },
]
  .map((item) => JSON.stringify(item))
  .join('\n');
