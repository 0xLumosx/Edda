import fs from 'node:fs';
import { parentPort, workerData } from 'node:worker_threads';
import { saveDatasetRecords } from './datasets.mjs';
import { buildWorkCorpus } from './workCorpus.mjs';

const { inputs, userId } = workerData;
const saved = [];
try {
  const sources = inputs.map(({file_path, ...meta}) => ({
    ...meta, rows:fs.readFileSync(file_path,'utf8').split(/\r?\n/).filter(x => x.trim()).map(x => JSON.parse(x)),
  }));
  const {plan,counts,works,buckets,skipped} = buildWorkCorpus(sources);
  const names = {cpt:'CPT', sft:'续写与收束 SFT', long:'长上下文 SFT', dpo:'防复读 DPO'};
  for (const [stage, records] of Object.entries(buckets)) {
    const name = `${names[stage]} · ${plan.slice(0,8)}`;
    const format = stage === 'cpt' ? 'text_cpt' : stage === 'dpo' ? 'dpo_preference' : 'messages';
    records[0].edda.works = works;
    const measured = records.filter(r=>r.sftBudget).map(r=>r.sftBudget);
    if (measured.length) {
      const models = new Set(measured.map(m=>m.targetModel));
      if (models.size !== 1) throw new Error('反向提炼的训练底座不同，请按同一个目标模型提炼');
      records[0].edda.measured = {targetModel:measured[0].targetModel,
        maxTokens:measured.reduce((n,m)=>Math.max(n,m.tokens),0), count:measured.length};
    }
    saved.push(saveDatasetRecords({userId,name,filename:name + '.jsonl',format,records,tags:['作品隔离',stage]}));
  }
  parentPort.postMessage({plan,counts,works,skipped,saved});
} catch (error) {
  for (const item of saved) fs.rmSync(item.filePath,{force:true});
  throw error;
}
