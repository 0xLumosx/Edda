import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { streamNovelCompletion } from '../src/lib/stream.ts';
import { runChapter } from '../src/lib/chapterFlow.ts';
import { inspectProse } from '../src/lib/proseQuality.ts';

export async function compare({models, cases, seeds, output, request}) {
  const api = async (route, payload) => {
    const response = await request(route, payload ? {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload),
    } : {});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || '请求失败 ' + response.status);
    return data;
  };
  const available = await api('/api/models');
  if (!available.connected) throw new Error('没有在线推理卡');
  if (!(await api('/api/editor/status')).editorBrain.ready) throw new Error('请先配置编辑脑');
  const adapters = new Set(available.adapters.filter(a => a.compatibleOnline && a.artifactType==='lora').map(a=>a.adapterKey));
  if (!models.length || models.some(m => !adapters.has(m) && !available.onlineBases.includes(m))) {
    throw new Error('对照模型与在线底座不匹配');
  }
  if (!cases.length || cases.some(c=>!c.prompt?.trim() || !Number.isInteger(c.target) || c.target<350 || c.target>8000) ||
      !seeds.length || seeds.some(s=>!Number.isInteger(s) || s<0 || s>2147483000)) throw new Error('检查题目、字数或种子');
  fs.mkdirSync(output,{mode:0o700});
  const rows = [];
  for (const [i,item] of cases.entries()) for (const seed of seeds) {
    const editorCache = new Map();
    for (const [k,model] of models.entries()) {
      const settings = {model,temperature:0.78,topP:0.9,topK:0,minP:0.06,repetitionPenalty:1,
        presencePenalty:0.15,dryMultiplier:0.8,loraScale:adapters.has(model)?0.65:1,enableThinking:false};
      const signal = AbortSignal.timeout(3600000);
      let calls = 0, tokens = 0;
      const result = await runChapter({
        prompt:item.prompt, target:item.target, multi:true, short:false,
        title:'',chapter:item.title || '',previous:'',existing:'',memory:'',style:'',signal,
        progress:()=>{},publish:()=>{},
        edit: async (messages, temperature, maxTokens) => {
          const payload = {messages,temperature,maxTokens,prefer:'editor_api'};
          const key = JSON.stringify(payload);
          if (!editorCache.has(key)) editorCache.set(key,(await api('/api/editor/complete',payload)).content);
          return editorCache.get(key);
        },
        write: async (messages,maxTokens,delta)=>{
          const r = await streamNovelCompletion({...settings, messages, maxTokens, signal, seed:seed + calls++,
            onDelta:({content})=>delta(content)},request);
          if (adapters.has(model) && (r.effectiveLoraScale == null || Math.abs(r.effectiveLoraScale-settings.loraScale)>0.001)) {
            throw new Error('未确认适配器强度，停止对照');
          }
          tokens += r.tokenCount;
          return r;
        },
      });
      const metrics = inspectProse(item.prompt,result.text);
      const summary = {case:i+1,model,seed,engine:available.activeWorker.engine,chars:metrics.chars,
        target:item.target,attainment:Math.round(100*metrics.chars/item.target),calls,tokens,
        repeat:metrics.repeat,dialogue:metrics.dialogue,copy:metrics.copy,missing:metrics.missing,
        warnings:result.warnings,stopped:result.stopped};
      const file = path.join(output,`case-${i+1}-seed-${seed}-model-${k+1}.json`);
      fs.writeFileSync(file,JSON.stringify({summary,settings,item,result},null,2),{flag:'wx',mode:0o600});
      fs.appendFileSync(path.join(output,'results.jsonl'),JSON.stringify(summary)+'\n',{mode:0o600});
      rows.push(summary);
    }
  }
  return rows;
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href===import.meta.url) {
  const [input,output,...models] = process.argv.slice(2);
  const {EDDA_USERNAME:username,EDDA_PASSWORD:password} = process.env;
  const base = new URL(process.env.EDDA_URL || 'http://127.0.0.1:3880');
  if (!username || !password || !input || !output || !models.length) {
    throw new Error('需设置 EDDA_USERNAME 和 EDDA_PASSWORD。用法 node scripts/compare_chapters.mjs 题目.json 新结果目录 模型键1 模型键2');
  }
  if (base.protocol!=='https:' && !['127.0.0.1','localhost','[::1]'].includes(base.hostname)) throw new Error('远程连接需 HTTPS');
  const login = await fetch(base.origin+'/api/auth/login',{method:'POST',redirect:'error',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({username,password})});
  if (!login.ok || !login.headers.get('set-cookie')) throw new Error('登录失败');
  const cookie = login.headers.get('set-cookie').split(';')[0];
  const request = (route,init) => fetch(base.origin+route,{...init,redirect:'error',headers:{...init.headers,cookie}});
  try {
    const {cases,seeds} = JSON.parse(fs.readFileSync(input,'utf8'));
    console.table(await compare({cases,models,output,seeds,request}));
  } finally {
    await request('/api/auth/logout',{method:'POST'});
  }
}
