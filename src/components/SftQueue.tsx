import {gpuStep} from '../lib/bookReview';
import {bookTracks} from '../lib/bookTracks';
import {BookProgress} from './BookProgress';
import {gpuDisplayName,gpuSummary} from '../lib/gpuLabels';
import { useState } from 'react';
import { Play, Queue } from '@phosphor-icons/react';
import { api } from '../lib/api';
import type { DatasetItem, DatasetQueue, SftQueueItem, SftQueueSnapshot } from '../types';

const labels = {waiting:'等待推理节点连接',scanning:'MacBERT 本地校对',reviewing:'DeepSeek 复核',planning:'核对场景边界',extracting:'提炼剧情',queued:'排队中'};
const results = {done:'已入库',paused:'已暂停',failed:'提炼失败',cancelled:'已取消排队',interrupted:'服务重启，请重新确认提炼参数和临时渠道'};
const beijing=(ts:number)=>new Date(ts).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',month:'numeric',day:'numeric',hour:'2-digit',minute:'2-digit',hour12:false});
const nextMorning=()=>Math.floor((Date.now()-3600000)/86400000+1)*86400000+3600000;

export function SftQueue({queue,datasets,openBook,stop,retry,isAdmin,refresh,showToast,stale}:{
  stale?:boolean;
  isAdmin:boolean;
  refresh:()=>Promise<void>;
  showToast:(message:string)=>void;
  datasets:DatasetItem[];
  queue:SftQueueSnapshot;
  openBook:(id:string)=>void;
  stop:(item:SftQueueItem)=>Promise<void>;
  retry:(id:string,reframe?:boolean)=>void;
}) {
  const [busy,setBusy]=useState('');
  const [mine,setMine]=useState(false);
  const [expanded,setExpanded]=useState(false);
  const [resumeError,setResumeError]=useState('');
  const [colabUntil,setColabUntil]=useState<number>();
  const [extra,setExtra]=useState('');
  const [pair,setPair]=useState('');
  const routing=isAdmin?queue.plotRouting:undefined;
  const binding=routing?.active;
  const tracks=bookTracks(queue);
  const pool=[...(routing?.primary||[]),...(routing?.partners||[])];
  const selected=binding?.selected||[];
  const selectedIds=selected.map(w=>w.id);
  const model=binding?.model||pool.find(w=>w.id===binding?.workerId)?.model;
  const choices=pool.filter(w=>w.model===model && !selectedIds.includes(w.id));
  const pairs=routing?.primary.flatMap(colab=>routing.partners.filter(w=>w.model===colab.model)
    .map(w=>({key:JSON.stringify([colab.id,w.id]),workerId:colab.id,partnerId:w.id,label:colab.name+' + '+gpuDisplayName(w.id,w.name)+' · '+w.model})))||[];
  const chosen=pairs.find(p=>p.key===pair);
  const [skipped,setSkipped]=useState<Array<{name:string;reason:string}>>([]);
  const names=new Map(datasets.map(d=>[d.id,d.name]));
  const scans=queue.scans;
  const parked=queue.parked;
  const total=queue.total+(scans?.total||0);
  const onlyMine=!!total && mine;
  const savedOrder=parked?[...parked.items,...(onlyMine?[]:parked.others)].sort((a,b)=>a.position-b.position):[];
  const team=isAdmin && !onlyMine;
  const resumeCount=team?savedOrder.length:parked?.items.length||0;
  const hasBooks=savedOrder.some(item=>item.kind==='book' && (team||!item.other));
  const canSchedule=team && savedOrder.every(item=>item.kind==='book');
  const active=Number(!!queue.total)+Number(!!scans?.total);
  const own=queue.items.length+(scans?.items.length||0);
  const visible=mine ? own : total;

  async function setNodes(nodeIds:string[]) {
    if(!binding||busy)return;
    setBusy('pair');setResumeError('');
    try {
      await api.changePlotPair({batchId:binding.batchId,workerId:binding.workerId,
        previousNodeIds:selectedIds,nodeIds});
      setExtra('');
      showToast('本批已选 '+nodeIds.length+' 张卡，已发出的请求会正常完成');
    } catch(err) {setResumeError((err as Error).message);}
    finally {await refresh();setBusy('');}
  }

  async function resume() {
    if(!parked?.revision || !resumeCount || busy) return;
    setBusy('resume');setResumeError('');setSkipped([]);
    try {
      const result=await api.resumePaused({scope:team?'team':'mine',revision:parked.revision,
        colabUntil:canSchedule?colabUntil:undefined,
        plotPair:canSchedule && chosen?{workerId:chosen.workerId,partnerId:chosen.partnerId}:undefined,
        consent:!!parked.channel && hasBooks,channelVersion:parked.channel?.version});
      setColabUntil(undefined);
      setPair('');
      setSkipped(result.skipped);
      showToast('已按原顺序恢复 '+result.accepted+' 项'+(result.skipped.length?'，另有 '+result.skipped.length+' 项仍暂停':''));
    } catch(err) {
      setResumeError((err as Error).message);
    } finally {
      await refresh();
      setBusy('');
    }
  }

  function lane(group:DatasetQueue, local:boolean) {
    const items=[...group.items,...(mine?[]:group.others||[])].sort((a,b)=>a.position-b.position);
    if(!items.length) return null;
    const independent=!local && !!tracks;
    const heading=local?'本地校对':independent?'入库顺序':'SFT 提炼与核对';
    return <div className="sft-lane">
      <h4>{heading}<span>{independent?'按原排位入库':'处理中 1 · 等待 '+(group.total-1)}</span></h4>
      <ol className="sft-queue-items" aria-label={heading}>
        {items.map(item=>{
          const {progress:p,position,id,kind}=item;
          const draft=p.draftWindow;
          const breaks=item.reviewBreaks?.filter(([,end])=>end>Date.now());
          const waiting=position>0;
          const running=independent && tracks.assigned(position).length>0;
          const task=kind+':'+(id??position);
          const name=kind==='book' ? item.name || '未命名书稿' :
            (id && names.get(id)) || item.name || '团队数据集';
          const source=kind==='book'?'整本处理':item.reframe?'本地重建':item.migrate?'迁移与重建':'数据集提炼';
          const provider=!item.reframe && !local && !item.other && item.provider &&
            ({worker:'团队节点',editor_api:'编辑脑',external:'外部模型'}[item.provider]);
          return <li key={task}>
            <div className="sft-task-info">
              <div className="sft-task-title">
                <span className={'sft-place'+((independent?running:!waiting)?' is-running':'')}>
                  {item.stopping?'正在暂停':independent?tracks.label(position):waiting?'排队第 '+position+' 位':'处理中'}
                </span>
                <strong>{name}</strong>
              </div>
              <span>{item.other?'其他成员':'我'} · {source}{provider && ' · '+provider}</span>
              {!waiting && item.until && <small>{gpuSummary(item.plotLabels)} · 北京时间 {beijing(item.until)} 自动暂停，保留推理节点</small>}
              {!waiting && !!breaks?.length && <small>
                {gpuSummary(item.plotLabels)} · {p.lanes?'剧情复核':'DeepSeek'} 暂停时段（北京时间）{breaks.map(([start,end])=>beijing(start)+'–'+beijing(end).slice(-5)).join('、')}
              </small>}
              {!waiting && !independent && draft && <div className="sft-task-state">
                {draft.recovering && 'DeepSeek 暂时不可用 · '}
                {draft.waiting?'可处理的片段已用完，GPU 等待中':gpuStep(draft)+'《'+(draft.bookName||name)+'》 · '+draft.current+' / '+draft.total}
                {draft.resumeAt?' · 北京时间 '+beijing(draft.resumeAt)+(draft.recovering?' 再试':p.lanes?' 恢复剧情复核':' 恢复 DeepSeek'):' · 复核重试次数已用完'}
                {!!draft.skipped && ' · '+draft.skipped+' 本预提炼未完成，保留原排位'}
              </div>}
              {!waiting && !independent && !draft && <div className="sft-task-state">
                {item.stage==='planning' && p.extracted!==undefined?'场景切分与剧情提炼并行 · 已切分批次':
                  kind==='book' && item.stage==='extracting'?'提炼剧情并核对原文':labels[item.stage]}
                {p.total>0 && ' · '+p.current+' / '+p.total}
              </div>}
              {!waiting && !independent && (draft||p).total>0 && <progress aria-label={name+' 处理进度'} max={(draft||p).total} value={(draft||p).current}/>}
              {!waiting && !independent && draft && <small>本时段生成 {draft.drafted} 次 · 未复核的初稿不会入库</small>}
              {!waiting && !independent && !draft && !item.other && <small>{[p.kept!==undefined && '保留 '+p.kept+' 条',p.reused!==undefined && '复用 '+p.reused+' 条',
                p.extracted!==undefined && '新提炼 '+p.extracted+' 次',p.retries!==undefined && '重试 '+p.retries+' 次'].filter(Boolean).join(' · ')}</small>}
            </div>
            {!item.other && <div className="toolbar-group">
              {kind==='book' && <button type="button" className="link-btn" onClick={()=>openBook(item.id)}>查看详情</button>}
              <button type="button" className="btn" disabled={!!busy||item.stopping}
                onClick={async()=>{setBusy(task);try{await stop(item);}finally{setBusy('');}}}>
                {waiting?'取消排队':'暂停处理'}
              </button>
            </div>}
          </li>;
        })}
      </ol>
    </div>;
  }

  return <section className="sft-queue" aria-label="数据集处理队列">
    <div className="sft-queue-header">
      <h3><Queue size={16} aria-hidden="true"/>数据集处理队列</h3>
      <span className="tabular">{tracks?'队列共 '+total+' 项':total ? '处理中 '+active+' · 排队 '+(total-active) : savedOrder.length?'已暂停 '+savedOrder.length:'当前空闲'}</span>
    </div>
    {tracks && <BookProgress batch={tracks} stale={stale}/>}
    {binding && <div className="plot-routing">
      <div className="sft-queue-header">
        <strong>本批提炼节点 · {binding.count} 本</strong>
      </div>
      <div className="plot-routing-load">
        {selected.map(({id,label:raw})=>{
          const label=gpuDisplayName(id,raw);
          const node=binding.ready.find(w=>w.id===id);
          return <div className={'plot-node'+(node?'':' plot-node--waiting')} key={id}>
            <span title={id}>{label}<small>{node?
              '在途 '+node.inFlight+' / '+node.limit+' · 本次返回 '+node.completed+' 次':'等待就绪'}</small></span>
            {selected.length>1 && <button type="button" className="link-btn" disabled={!!busy||!binding.ready.some(w=>w.id!==id)}
              aria-label={'从本批移除 '+label} onClick={()=>void setNodes(selectedIds.filter(x=>x!==id))}>移出本批</button>}
          </div>;
        })}
      </div>
      {selected.length<4 && choices.length>0 && <div className="plot-routing-select">
        <select className="minimal-input" aria-label="选择协作节点" value={extra} disabled={!!busy}
          onChange={e=>setExtra(e.target.value)}>
          <option value="">选择协作节点</option>
          {choices.map(w=><option key={w.id} value={w.id}>{gpuDisplayName(w.id,w.name)} · {w.model} · {w.id}</option>)}
        </select>
        <button type="button" className="btn" disabled={!!busy || !choices.some(w=>w.id===extra)}
          onClick={()=>void setNodes([...selectedIds,extra])}>加入本批</button>
      </div>}
      <small>只向选中的节点发送片段。预提炼期间一次处理一本，复核和入库按队列顺序进行。可加入使用同一底座的 Colab L4、A100、H100 或 RTX 4090，最多 4 张。移出后，已发出的请求会正常完成。复核时段和排位不变。</small>
    </div>}
    {total>0 && <>
      <div className="sft-queue-header sft-queue-filters">
        <div className="segmented" role="group" aria-label="队列范围">
          <button type="button" aria-pressed={!mine} className={'segmented-item'+(!mine?' is-active':'')}
            onClick={()=>setMine(false)}>完整队列 {total}</button>
          <button type="button" aria-pressed={mine} className={'segmented-item'+(mine?' is-active':'')}
            onClick={()=>setMine(true)}>只看我的 {own}</button>
        </div>
        {visible>3 && <button type="button" className="link-btn" aria-expanded={expanded}
          onClick={()=>setExpanded(!expanded)}>{expanded?'收起列表':'展开全部'}</button>}
      </div>
      <p className="field-hint">本地校对和 SFT 提炼分别排队。关闭网页后继续处理，取消排队会保留断点。</p>
      {!visible ? <p className="field-hint">你当前没有进行中或排队的任务。</p> :
        <div className={'sft-lanes'+(expanded || visible<=3?' is-expanded':'')} key={String(mine)}>
          {scans && lane(scans,true)}
          {lane(queue,false)}
        </div>}
    </>}
    {resumeError && <p role="alert" className="field-hint">{resumeError}</p>}
    {!!skipped.length && <div className="sft-resume-issues" role="status">
      {skipped.map((entry,i)=><div key={i}>{entry.name} · {entry.reason}</div>)}
      <button type="button" className="link-btn" onClick={()=>setSkipped([])}>收起提示</button>
    </div>}
    {parked && savedOrder.length>0 && <details className="sft-parked" open={!total}>
      <summary>{parked.maintenance?'维护前的队列':'暂停队列'} · 已暂停 {savedOrder.length} 项</summary>
      {resumeCount>0 && <div className="sft-resume">
        <div>
          <strong>{team?'全队':'我的'} {resumeCount} 项将按原顺序加入队尾，从已保存的断点继续。</strong>
          {hasBooks && parked.channel ? <p className="field-hint">
            点击即确认按原参数处理。DeepSeek 将按需接收疑点上下文、训练和验证正文及对应剧情，调用可能产生费用。
            {' '}{parked.channel.host} · {parked.channel.model}
          </p> : <p className="field-hint">保留原参数和提炼渠道。外部模型按服务商价格计费。</p>}
          {hasBooks && parked.maintenance && !parked.channel && <p role="alert">维护前的整本任务需要先配置 DeepSeek 编辑脑。</p>}
          {canSchedule && <label className="field-hint">
            <input type="checkbox" checked={!!colabUntil} disabled={!!busy}
              onChange={e=>setColabUntil(e.target.checked?nextMorning():undefined)}/>
            使用 Colab，按北京时间 {beijing(colabUntil||nextMorning())} 暂停本批，保留节点供试写
          </label>}
          {canSchedule && (pairs.length>0 || !!pair) && <label className="field-hint">
            双卡协作（选填）
            <select className="minimal-input" value={pair} disabled={!!busy} onChange={e=>setPair(e.target.value)}>
              <option value="">不启用双卡</option>
              {pairs.map(p=><option key={p.key} value={p.key}>{p.label} · {p.partnerId}</option>)}
            </select>
            {pair && (chosen?'确认恢复后，仅这两台节点接收本批待提炼片段。':'所选节点已离线，请重新选择。')}
          </label>}
        </div>
        <button type="button" className="btn btn--primary"
          disabled={!parked.revision || !!busy || (canSchedule && !!pair && !chosen) || (hasBooks && parked.maintenance && !parked.channel)}
          onClick={()=>void resume()}>
          <Play size={14} weight="fill" aria-hidden="true"/>
          {busy==='resume'?'正在恢复…':team?'一键恢复全部':'恢复我的任务'}
        </button>
      </div>}
      <ol>
        {savedOrder.map(item=><li key={item.position}>
          <span className="sft-place">{item.position+1}</span>
          <span>{item.name || '未命名书稿'}
            {item.progress?.total>0 && <small>　{item.progress.current} / {item.progress.total}</small>}
          </span>
          {!item.other && <button type="button" className="btn" disabled={!!busy}
            onClick={()=>item.kind==='book'?openBook(item.id):retry(item.id,item.reframe)}>
            {item.kind==='book'?'继续处理':'核对参数'}
          </button>}
        </li>)}
      </ol>
    </details>}
    {queue.recent.length>0 && <details className="sft-recent">
      <summary>最近的数据集提炼结果 · {queue.recent.length} 份
        {queue.recent.some(r=>r.status==='failed'||r.status==='interrupted') && ' · 有任务需要检查'}</summary>
      {queue.recent.map(r=><div key={r.id}>
        <strong>{names.get(r.id) || r.name} · {results[r.status]}</strong>
        {r.status==='done' && <span>生成「{r.outputName}」共 {r.count} 条</span>}
        {r.error && <span>{r.error}</span>}
        {r.stats && <>
          {r.stats.omittedTails!=null && <span>本地重建，省略无法核实的前文 {r.stats.omittedTails} 条。剧情和答案保留。</span>}
          <span>正文样本 {r.stats.keptNovelSamples} 条，通用回放 {r.stats.mixedReplayCount} 条。</span>
          <span>复用 {r.stats.reused} 条，新提炼 {r.stats.extracted} 条，编辑请求 {r.stats.apiCalls} 次，待补提 {r.stats.needsRepair} 条，未匹配 {r.stats.unmatched} 条，异常 {r.stats.invalid} 条。</span>
          <span>最长 {r.stats.maxTokens} / {r.stats.cutoffLen} tokens，重拆 {r.stats.splitCount} 次，超限跳过 {r.stats.overBudget} 段，回放跳过 {r.stats.skippedReplay} 条，质检未通过 {r.stats.skippedFailed} 条（含超限）。</span>
          {r.stats.failures?.map(f=><span key={f.index}>第 {f.index+1} 段　{f.reason}</span>)}
        </>}
        {r.status!=='done' && <button type="button" className="link-btn" onClick={()=>retry(r.id,r.reframe)}>重新确认参数</button>}
      </div>)}
    </details>}
  </section>;
}
