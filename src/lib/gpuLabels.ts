// The hub uses a stable worker ID. A connection's position changes on reconnect.
const numberedInference = /^wk_gpu-infer-([1-9]\d*)_/;
const numberedTrainer = /^wk_gpu-train-([1-9]\d*)_/;

export function compareGpuNodes(a:{id:string}, b:{id:string}) {
  const slot = (id:string) => Number(numberedInference.exec(id)?.[1] ?? Number.MAX_SAFE_INTEGER);
  return slot(a.id) - slot(b.id) || a.id.localeCompare(b.id, 'en', {numeric:true});
}

export function gpuDisplayName(id:string, fallback:string, gpuName?:string) {
  const trainer = numberedTrainer.exec(id);
  const number = trainer?.[1] ?? numberedInference.exec(id)?.[1];
  if (!number) return fallback;

  // Only the inference queue can omit the model for a known RTX 4090.
  const model = trainer
    ? gpuName?.trim().replace(/^NVIDIA\s+/i, '').replace(/^GeForce\s+/i, '')
    : /\bRTX 4090$/i.test(gpuName ?? 'RTX 4090') ? 'RTX 4090' : undefined;
  if (!model || /^(?:CPU|Unknown GPU)$/i.test(model)) return fallback;
  return model + ' · ' + number.padStart(2, '0');
}

// plotEngine describes a scheduling capability, not the model serving this card.
export function liveEngine(w:{engine?:string;precision?:string;status:string;role?:string}) {
  if(w.role==='train'||w.status==='training')return '';
  if(w.status==='error')return '引擎异常';
  if(w.status==='loading_model')return '引擎加载中';
  if(w.engine==='switching'||w.status==='switching_model')return '引擎切换中';
  if(!w.engine||w.precision==='unloaded')return '引擎待确认';
  if(w.engine==='vllm')return 'vLLM';
  if(w.engine==='transformers')return 'Transformers';
  return w.engine;
}

// Queue summaries for collaborators contain hardware types only, never node IDs.
export function gpuSummary(labels?:string[]) {
  const counts=new Map<string,number>();
  for(const label of labels||[])counts.set(label,(counts.get(label)||0)+1);
  return Array.from(counts,([label,n])=>n===1?label:label+' × '+n).join(' + ')||'提炼节点';
}
