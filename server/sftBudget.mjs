import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { DATA_DIR, DEFAULT_BASE_MODEL } from './db.mjs';

export const REWRITE_VERSION = 4;

export function splitNatural(text) {
  const points = [...text.matchAll(/[。！？!?][”’」』）)]*|\n+/gu)]
    .map(m => m.index + m[0].length)
    .filter(n => text.slice(0,n).trim().length >= 120 && text.slice(n).trim().length >= 120);
  const at = points.sort((a,b) => Math.abs(a-text.length/2) - Math.abs(b-text.length/2))[0];
  return at ? [text.slice(0,at).trim(), text.slice(at).trim()] : null;
}

export async function createBudget({targetModel=DEFAULT_BASE_MODEL,cutoffLen=1800}={}) {
  const model = String(targetModel || DEFAULT_BASE_MODEL).trim();
  const limit = Number(cutoffLen);
  if (!Number.isInteger(limit) || limit < 256 || limit > 16384) throw new Error('cutoff_len 必须是 256 到 16384 之间的整数');
  if (!/^Qwen\/Qwen3-[A-Za-z0-9][A-Za-z0-9._-]*$/.test(model)) throw new Error('请选择已安装的 Qwen/Qwen3 系列分词器');
  const root = path.join(process.env.EDDA_TOKENIZER_DIR || path.join(DATA_DIR,'tokenizers'),model);
  if (!fs.existsSync(path.join(root,'tokenizer.json'))) throw new Error('控制端未安装目标分词器 ' + model + '，不能按字符估算');
  const python = process.env.EDDA_TOKENIZER_PYTHON || path.join(DATA_DIR,'tokenizer-env','bin','python');
  const script = fileURLToPath(new URL('./qwen_tokens.py', import.meta.url));
  const child = spawn(python,['-I','-B',script,root],{stdio:['pipe','pipe','pipe'],
    env:{...process.env,HF_HUB_OFFLINE:'1',TOKENIZERS_PARALLELISM:'false',PYTHONIOENCODING:'utf-8'}});
  const lines = createInterface({input:child.stdout})[Symbol.asyncIterator]();
  let detail = '';
  child.on('error',e=>{ detail=e.message; });
  child.stdin.on('error',e=>{ detail=e.message; });
  child.stderr.on('data',b=>{detail=(detail+String(b)).slice(-400);});
  const read = async () => {
    const timer = setTimeout(()=>child.kill(),60000);
    try {
      const {value,done} = await lines.next();
      if (done) throw new Error('官方分词器不可用，请检查本地 Python 环境和模型文件。' + detail);
      const result = JSON.parse(value);
      if (result.error) throw new Error(result.error);
      return result;
    } finally {clearTimeout(timer);}
  };
  try {
    const info = await read();
    const config = {targetModel:model,cutoffLen:limit,thinking:false,templateVersion:REWRITE_VERSION,...info};
    return {config, close:()=>child.stdin.end(), async measure(messages) {
      child.stdin.write(JSON.stringify(messages)+'\n');
      return {...config,...await read()};
    }};
  } catch (err) { child.kill(); throw err; }
}

export async function fitMessages(budget, variants, extra={}) {
  let last;
  for (const messages of variants) {
    last = await budget.measure(messages);
    if (last.tokens <= last.cutoffLen) {
      const hasTail=messages.some(m=>m.role==='user' && m.content.startsWith('【上一段已定稿末尾'));
      const position=hasTail?(extra.sceneEnd?'ending':'middle'):(extra.sceneEnd?'single':'opening');
      return {messages,sftBudget:{...last,...extra,...(extra.task==='rewrite'?{position}:{})}};
    }
  }
  return {overflow:last.tokens};
}
