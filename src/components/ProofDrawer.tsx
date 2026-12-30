import {useEffect,useState} from 'react';
import {X} from '@phosphor-icons/react';
import type {DatasetItem,ProofEdit,ProofInput,ProofReport} from '../types';
import {api} from '../lib/api';

type Candidate=ProofEdit & {selected?:boolean};
type Props={source:DatasetItem;datasets:DatasetItem[];close:()=>void;refresh:()=>void};

export function ProofDrawer({source,datasets,close,refresh}:Props) {
  const [report,setReport]=useState<ProofReport>();
  const [input,setInput]=useState<ProofInput>();
  const [edits,setEdits]=useState<Candidate[]>([]);
  const [sft,setSft]=useState('');
  const [limit,setLimit]=useState(1800);
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState('');
  useEffect(()=>{
    let canceled=false;
    if(source.proofRevision) api.proofReport(source.id).then(r=>{if(!canceled)setReport(r);}).catch(e=>setError(e.message));
    else api.proofPreview(source.id).then(r=>{
      if(!canceled){setInput(r);setEdits(r.edits);}
    }).catch(e=>setError(e.message));
    return ()=>{canceled=true;};
  },[source.id,source.proofRevision]);

  const selected=edits.filter(x=>x.selected);
  function change(i:number,patch:Partial<Candidate>) {
    setEdits(old=>old.map((x,n)=>i===n?{...x,...patch}:x));
  }
  async function save() {
    if(!input || busy) return;
    setBusy(true);setError('');
    try {
      const pair=sft?await api.proofPreview(source.id,sft):input;
      const r=await api.proofSave({...pair,sourceSha256:input.sourceSha256,edits:selected,cutoffLen:limit,trainingCutoff:Math.min(1800,limit)});
      setReport(r);refresh();
    } catch(e){setError((e as Error).message);}
    finally{setBusy(false);}
  }
  const original=datasets.find(d=>d.id===(report?.sourceId||source.id));
  return <>
    <div className="inspector-backdrop" onClick={busy?undefined:close} aria-hidden="true"/>
    <aside className="inspector-drawer inspector-drawer--wide proof" aria-label="原著校对">
      <div className="drawer-header">
        <h2 className="drawer-title">{report?'校订记录':'错字与 OCR 校对'}</h2>
        <button type="button" className="icon-btn" disabled={busy} onClick={close} aria-label="关闭校对"><X size={16}/></button>
      </div>
      <strong>{source.name}</strong>
      {original?.originals?.map((f,i)=><a className="link-btn" key={i}
        href={'/api/datasets/'+original.id+'/original/'+i} download>下载清洗前的原件 · {f.name}</a>)}
      {error && <div role="alert">{error}</div>}
      {report?<div className="proof-stack">
        <div role="status">版本 {report.revision.slice(0,7)} · 已更正 {report.edits.length} 处 · 原数据保留</div>
        {report.total>0 && <>
          <div>共 {report.total} 条，改动正文 {report.changed} 条，沿用剧情 {report.reused} 条，重提 {report.refreshed} 条，回放 {report.replay} 条。</div>
          <div>最长 {report.maxTokens} / {report.budget?.cutoffLen} tokens · {report.review} 条待复核</div>
        </>}
        {report.trainingId && <a className="link-btn" href={api.datasetDownloadUrl(report.trainingId)} download>下载 SFT 训练版 · {report.trainingIndexes.length} 条 · 上限 {report.trainingCutoff}</a>}
        {report.cleanCptId && <a className="link-btn" href={api.datasetDownloadUrl(report.cleanCptId)} download>下载 CPT 训练版 · 排除 {report.heldRows.length} 段疑似缺字</a>}
        <a className="link-btn" href={'/api/datasets/'+report.datasetIds[0]+'/proof'} download="corrections.json">下载更正清单和样本对应表</a>
        {report.edits.map((e,i)=><div className="proof-entry" key={i}>
          <small>原文第 {e.index+1} 段 · 偏移 {e.offset} · {e.semantic?'语义变化':'正字'}</small>
          <strong>{e.before} → {e.after||'删除'}</strong><span>{e.reason}</span>
        </div>)}
      </div>:input?<div className="proof-stack">
        <p>本地规则找到 {input.edits.length} 处疑点。只勾选能确认的错字和识别错误，保留原句、专名和旧体写法。不确定的缺字请取消勾选。另存时保留完整校订版，含待复核样本时附带过滤后的训练版。</p>
        <label className="field-group">同步 SFT
          <select className="minimal-input" value={sft} onChange={e=>setSft(e.target.value)} disabled={busy}>
            <option value="">只另存 CPT 原文</option>
            {datasets.filter(d=>d.format==='messages'&&!d.preview[0]?.edda).map(d=>
              <option key={d.id} value={d.id}>{d.name} · {d.sampleCount} 条</option>)}
          </select>
        </label>
        {sft && <label className="field-group">Qwen3-14B 完整序列上限
          <input type="number" className="minimal-input" min={256} max={16384} value={limit}
            disabled={busy} onChange={e=>setLimit(Number(e.target.value))}/>
        </label>}
        <div className="proof-actions">
          <button type="button" className="btn btn--primary" disabled={busy||!selected.length}
            onClick={()=>void save()}>{busy?'正在核对并保存…':'另存校订版（'+selected.length+' 处）'}</button>
          <button type="button" className="btn" disabled={busy} onClick={()=>setEdits(old=>[
            {index:0,offset:0,before:'',after:'',reason:'人工核对原文',semantic:false,selected:true},...old,
          ])}>添加更正</button>
        </div>
        <p className="field-hint">偏移从 0 开始，按原段 UTF-16 计。只有勾选“语义变化”且同步 SFT 时，才调用推理节点补提对应剧情。</p>
        {edits.map((e,i)=><fieldset key={i} className="proof-entry" disabled={busy}>
          <label><input type="checkbox" checked={!!e.selected} onChange={v=>change(i,{selected:v.target.checked})}/>
            {e.context?' 第 '+(e.index+1)+' 段 · 偏移 '+e.offset:' 应用这处更正'}</label>
          {e.context?<div>{e.context}</div>:<div className="form-row-2">
            <label>段号<input type="number" className="minimal-input" min={1} value={e.index+1} onChange={v=>change(i,{index:Number(v.target.value)-1})}/></label>
            <label>偏移<input type="number" className="minimal-input" min={0} value={e.offset} onChange={v=>change(i,{offset:Number(v.target.value)})}/></label>
          </div>}
          <div className="form-row-2">
            <label>原字词<input className="minimal-input" readOnly={!!e.context} value={e.before} onChange={v=>change(i,{before:v.target.value})}/></label>
            <label>更正为<input className="minimal-input" value={e.after} maxLength={24} onChange={v=>change(i,{after:v.target.value})}/></label>
          </div>
          <input aria-label="更正理由" className="minimal-input" value={e.reason} onChange={v=>change(i,{reason:v.target.value})}/>
          <label><input type="checkbox" checked={e.semantic} onChange={v=>change(i,{semantic:v.target.checked})}/> 语义变化，需重新提炼剧情</label>
        </fieldset>)}
      </div>:!error && '正在读取…'}
    </aside>
  </>;
}
