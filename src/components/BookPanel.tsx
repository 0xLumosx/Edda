import {useEffect,useRef,useState} from 'react';
import {X} from '@phosphor-icons/react';
import {api} from '../lib/api';
import type {BookJob,BookOptions} from '../lib/bookReview';

const label = {
  scanning:'本地校对中',ready:'待确认参数',reviewing:'DeepSeek 复核中',reviewed:'已复核，待提炼',
  planning:'DeepSeek 判断场景边界',extracting:'提炼剧情并核对原文',paused:'已暂停',failed:'待重试',done:'已入库',excluded:'未入库',
};
const active=(j:BookJob)=>['scanning','reviewing','planning','extracting'].includes(j.status);
const defaults:BookOptions={targetModel:'Qwen/Qwen3-14B',cutoffLen:1800,minQualityScore:3,
  mixGeneralReplay:false,styleHint:'',bookTheme:'',provider:'worker'};

function BookDrawer({job,close,update}:{job:BookJob;close:()=>void;update:(job:BookJob)=>void}) {
  const [params,setParams]=useState(job.params||defaults);
  const [error,setError]=useState('');
  const [busy,setBusy]=useState(false);
  const [editing,setEditing]=useState(false);
  const [renderMessage,setRenderMessage]=useState('');
  const renderAgain=async()=>{
    setBusy(true);setRenderMessage('');setError('');
    try {
      const {job:next,version,reused}=await api.renderBook(job.id,{targetModel:params.targetModel,cutoffLen:params.cutoffLen});
      setRenderMessage((reused?'已有相同版本，直接复用':'已另存到团队仓库')+' · '+version.count+' 条 · '+version.id);
      update(next);
    } catch(e){setRenderMessage((e as Error).message);}
    finally{setBusy(false);}
  };
  const [lines,setLines]=useState<string[]>([]);
  const [starts,setStarts]=useState<{line:number;heading:boolean;name:string}[]>([]);
  const adjust=async(save:boolean)=>{
    setBusy(true);setError('');
    try{
      if(save) {
        update(await api.setBookBoundaries(job.id,{boundaryHash:job.boundaryHash,starts}));
        setEditing(false);
      } else {
        const {lines}=await api.bookParagraphs(job.id);
        setLines(lines);
        setStarts((job.bounds||[]).map(({line,heading,name})=>({line,heading,name})));
        setEditing(true);
      }
    } catch(e){setError((e as Error).message);}
    finally{setBusy(false);}
  };
  const pending=job.candidates-job.reviewed;
  const running=active(job);
  const retryScan=!job.device;
  const canRun=!running && !['done','excluded'].includes(job.status);
  const blocked=!job.channel;
  const link='/api/book-jobs/'+job.id;
  const {progress,summary,synthStats}=job;
  const act=async(action:'stop'|'review'|'run')=>{
    setBusy(true);setError('');
    try {
      update(action==='stop'?await api.stopBook(job.id):await api.confirmBook(job.id,{
        ...params,boundaryHash:job.boundaryHash,reviewOnly:action==='review',consent:!retryScan,sceneConsent:action==='run' && !retryScan,channelVersion:job.channel?.version,
      }));
    } catch(e) {setError((e as Error).message);}
    finally {setBusy(false);}
  };
  return <>
    <div className="inspector-backdrop" aria-hidden="true" onClick={close}/>
    <aside className="inspector-drawer inspector-drawer--wide proof" aria-label="整本校对与提炼">
      <div className="drawer-header">
        <h2 className="drawer-title">整本校对与提炼</h2>
        <button type="button" className="icon-btn" onClick={close} aria-label="关闭处理进度"><X size={16}/></button>
      </div>
      <div className="proof-stack">
        <div className="proof-entry">
          <strong>{job.name} · {label[job.status]}</strong>
          <div className="book-links">
            <a className="link-btn" download href={link+'/original'}>下载原始 TXT</a>
            {job.hasArchive && <a className="link-btn" download="校订原文.jsonl" href={link+'/retained'}>下载校订原文（含留出作品）</a>}
            {job.device && <a className="link-btn" download="校对记录.json" href={link+'/report'}>下载校对记录</a>}
          </div>
          {job.chars!==undefined && <span>清洗后 {job.chars.toLocaleString()} 字 · {job.chunks} 块 · {job.device?'MacBERT 已扫描':'等待本地扫描完成'}</span>}
          {job.device && <div>初筛 {job.candidates} 处 · 已复核 {job.reviewed} 处 · 未复核 {pending} 处</div>}
          {running && <div role="status">
            <progress value={progress.total?progress.current:undefined} max={progress.total||1}/>
            {progress.total>0 && <small>{progress.current} / {progress.total}　</small>}
            <small>可以关闭窗口，任务会在后台继续。</small>
          </div>}
        </div>
        {job.error && <div role="alert">{job.error}</div>}
        {error && <div role="alert">{error}</div>}
        {job.bounds && job.device && <section className="proof-entry" aria-label="作品边界">
          <strong>作品边界 · {job.bounds.length} 部候选</strong>
          {!!job.shortWorks?.length && <small>以下作品太短，未计入可分组作品，原文已存档　{job.shortWorks.join('、')}</small>}
          {job.group ? <>
            <span>分组 {job.group.plan.slice(0,8)} · CPT 与 SFT 共用</span>
            {(['train','validation','test'] as const).map(split=><div key={split}>
              <b>{{train:'训练',validation:'验证',test:'测试留存'}[split]}</b>　{job.group!.works.filter(w=>w.split===split).map(w=>w.name).join('、')}
            </div>)}
          </> : <small>{(job.workCount??job.bounds.length)<3
            ?'不足三部独立作品，将保留普通配套数据。以后可选其他原文一起分组。'
            :'将按作品分别留出验证和测试。测试原文只留在校订档案，不参与提炼、训练或验证。'}</small>}
          {!editing && <div className="work-candidates">
            {job.bounds.map((b,i)=><details key={b.line} open={b.duplicate || (job.bounds!.length>1 && b.reason.includes('存疑'))}>
              <summary>{i+1}. {b.name}　·　第 {b.line} 段起　·　{b.chars} 字　{b.reason}</summary>
              <div>开头　{b.first}</div><div>末尾　{b.last}</div>
              {b.duplicate && <span role="alert">正文与另一作品重复，请核对边界或上传去重副本。</span>}
            </details>)}
          </div>}
          {canRun && !job.summary && !job.reviewed && !editing &&
            <button type="button" className="btn" disabled={busy} onClick={()=>adjust(false)}>调整篇名、拆分或合并</button>}
          {editing && <>
            <small>按清洗后非空段落编号，范围 1 至 {lines.length}。在起始段号下方核对该行原文。仅勾选标题时跳过该行。</small>
            <div className="work-candidates">
              {starts.map((b,i)=>{
                const change=(part:Partial<typeof b>)=>setStarts(starts.map((v,k)=>k===i?{...v,...part}:v));
                const next=starts[i+1]?.line??lines.length+1;
                return <div className="work-edit" key={i}>
                  <label>篇名<input className="minimal-input" value={b.name} onChange={e=>change({name:e.target.value})}/></label>
                  <label>起始段号<input type="number" min={1} max={lines.length} className="minimal-input" disabled={!i} value={b.line||''}
                    onChange={e=>change({line:Number(e.target.value),heading:false})}/></label>
                  <small>第 {b.line} 段　{lines[b.line-1]}</small>
                  <small>末段　{lines[next-2]}</small>
                  <label><input type="checkbox" checked={b.heading} onChange={e=>change({heading:e.target.checked})}/> 起始段是标题</label>
                  <div className="book-links">
                    {next>b.line+1 && <button className="link-btn" type="button" onClick={()=>{
                      const line=Math.floor((b.line+next)/2);
                      setStarts([...starts.slice(0,i+1),{line,name:'新作品',heading:false},...starts.slice(i+1)]);
                    }}>从中拆分</button>}
                    {i>0 && <button className="link-btn" type="button" onClick={()=>setStarts(starts.filter((_,k)=>k!==i))}>合入上一篇</button>}
                  </div>
                </div>;
              })}
            </div>
            <div className="book-links">
              <button type="button" className="btn" disabled={busy} onClick={()=>adjust(true)}>应用边界并本地复扫</button>
              <button type="button" className="link-btn" disabled={busy} onClick={()=>setEditing(false)}>取消</button>
            </div>
          </>}
        </section>}
        {summary && <div className="proof-entry">
          <strong>已更正 {summary.corrections} 处 · 排除 {summary.excludedCount} 个句段</strong>
          <span>排除 {summary.removed} 字，保留 {summary.retained.toLocaleString()} 字（{(100*summary.retained/Math.max(1,job.chars||0)).toFixed(1)}%）</span>
          {!!job.heldSceneCount && <small>{job.heldSceneCount} 个无法确认的场景已从两份训练副本中排除，原件和校对记录保留。</small>}
          {!!job.cptOnly && <small>{job.cptOnly} 个较短或未完整停笔的片段只用于 CPT，详情见校对记录。</small>}
        </div>}
        {job.status==='done' && job.cptId && job.sftId && synthStats && <div className="proof-entry">
          <strong>配套数据集已保存到团队仓库</strong>
          <div className="book-links">
            <a className="link-btn" href={api.datasetDownloadUrl(job.cptId)} download>下载 CPT · {job.cptCount} 条</a>
            <a className="link-btn" href={api.datasetDownloadUrl(job.sftId)} download>下载 SFT · {job.sftCount} 条</a>
          </div>
          <span>共处理 {synthStats.totalProcessed} 段，正文通过 {synthStats.keptNovelSamples} 条，通用回放 {synthStats.mixedReplayCount} 条。</span>
          {synthStats.positions && <span>开场 {synthStats.positions.opening||0} · 幕中 {synthStats.positions.middle||0} · 收尾 {synthStats.positions.ending||0} · 独立段 {synthStats.positions.single||0}</span>}
          {job.sceneVersion && <small>复用剧情 {synthStats.reused} 条，重切 {synthStats.splitCount||0} 次，未采用的切点 {synthStats.refusedCuts||0} 个。原文位置、切分及跳过原因见校对记录。</small>}
          <small>低分 {synthStats.skippedLowQuality} 条，失败 {synthStats.skippedFailed} 条，其中超长 {synthStats.overBudget} 条。最长 {synthStats.maxTokens} tokens。</small>
          {job.sceneVersion && <details className="book-render">
            <summary>复用已审核剧情，另存 SFT</summary>
            <div className="proof-stack">
              <small>使用当前写作模板，在控制机重新计数。不会外发正文或调用 AI。保留原配套数据、作品分组和切点。超长时先缩短前文，仍放不下会停止，不截断正文。</small>
              <div className="form-row-2">
                <label className="field-group">目标模型
                  <input className="minimal-input" value={params.targetModel} disabled={busy}
                    onChange={e=>setParams({...params,targetModel:e.target.value})}/>
                </label>
                <label className="field-group">cutoff_len（完整序列）
                  <input className="minimal-input mono" type="number" min={256} max={16384}
                    value={params.cutoffLen||''} disabled={busy} onChange={e=>setParams({...params,cutoffLen:Number(e.target.value)})}/>
                </label>
              </div>
              <div className="book-links">
                <button className="btn" disabled={busy || !params.targetModel.trim() || !params.cutoffLen} onClick={renderAgain}>
                  {busy?'正在核对完整序列…':'按当前模板另存 SFT'}
                </button>
              </div>
              {renderMessage && <span role="status">{renderMessage}</span>}
              {job.renderings?.map(v=><div className="book-render-item" key={v.id}>
                <a className="link-btn" href={api.datasetDownloadUrl(v.id)} download>下载 {v.id===job.sftId?'原版':'副本'} · {v.count} 条</a>
                <small>{v.maxTokens} / {v.cutoffLen} tokens</small>
                <small>{v.targetModel} · 模板 v{v.templateVersion} · 回放 {v.replay} 条</small>
              </div>)}
            </div>
          </details>}
        </div>}
        {canRun && !retryScan && !editing && <>
          <div className="form-row-2">
            <label className="field-group">提炼渠道
              <select className="minimal-input" value={params.provider} onChange={e=>setParams({...params,provider:e.target.value as BookOptions['provider']})}>
                <option value="worker">团队推理节点</option>
                <option value="editor_api">DeepSeek 编辑脑</option>
              </select>
            </label>
            <label className="field-group">目标模型
              <input className="minimal-input" value={params.targetModel} onChange={e=>setParams({...params,targetModel:e.target.value})}/>
            </label>
            <label className="field-group">cutoff_len（完整序列）
              <input className="minimal-input mono" type="number" min={256} max={16384} value={params.cutoffLen||''}
                onChange={e=>setParams({...params,cutoffLen:Number(e.target.value)})}/>
            </label>
            <label className="field-group">最低质量分
              <select className="minimal-input" value={params.minQualityScore} onChange={e=>setParams({...params,minQualityScore:Number(e.target.value)})}>
                {[1,2,3,4,5].map(n=><option key={n}>{n}</option>)}
              </select>
            </label>
            <label className="field-group">目标文风（选填）
              <input className="minimal-input" value={params.styleHint} maxLength={500} onChange={e=>setParams({...params,styleHint:e.target.value})}/>
            </label>
            <label className="field-group">作品主题（选填）
              <input className="minimal-input" value={params.bookTheme} maxLength={500} onChange={e=>setParams({...params,bookTheme:e.target.value})}/>
            </label>
          </div>
          <label><input type="checkbox" checked={params.mixGeneralReplay} onChange={e=>setParams({...params,mixGeneralReplay:e.target.checked})}/> 混入通用回放样本</label>
          <div className="proof-entry book-disclosure">
            {pending>0 ? <>
              <strong>DeepSeek 复核 · {pending} 处待处理</strong>
              <span>错字复核只发送候选字词、位置、建议和相邻上下文。全书合计约 {job.contextChars} 字正文，分 {job.batches} 批，已完成批次不会重发。</span>
              <span>只改确认的错字。仍存疑的完整句段从两份训练副本中排除。可先复核查看实际保留比例。</span>
              {job.worstCase && <small>若全部候选都存疑，最多排除 {job.worstCase.sentences} 个句段（{job.worstCase.removed} 字），至少保留 {(100*(1-job.worstCase.removed/Math.max(1,job.chars||0))).toFixed(1)}% 的清洗后正文。</small>}
            </> : <strong>{job.candidates?'复核完成':'未发现需要外发复核的疑点'}</strong>}
            {job.bounds && job.bounds.length>=3 && <small>候选字词按全书校对。若校对后仍有至少三部作品，只提炼训练和验证作品，测试作品不送提炼。</small>}
            <strong>场景切分与剧情核对 · DeepSeek</strong>
            <span>生成数据集时，会把校订后可用于训练和验证的正文、同一作品的相邻语境和对应剧情分批发给 DeepSeek，判断换场、收尾与剧情是否对齐。测试作品不参与这两步。</span>
            {!!job.sceneEstimate && <small>按当前边界估计，场景切分约 {job.sceneEstimate.batches} 批，含相邻语境约 {job.sceneEstimate.chars.toLocaleString()} 字。逐条核对时还会发送正文和剧情，重切或纠错会增加调用。校对后以实际保留的文字为准。</small>}
            <span>{params.provider==='worker'
              ? '剧情初稿由团队节点提炼，切分与对齐仍会外发。'
              : '待提炼正文将连同主题和文风按段发给 DeepSeek。'}按原文生成改写训练样本，自动质检并按预算切分。</span>
            {blocked ? <span role="alert">请管理员配置并启用 DeepSeek 编辑脑，随后重新打开任务。</span>
              : <strong>{job.channel?.host} · {job.channel?.model}{job.channel?.canonical && '（官方接口也可能返回 '+job.channel.canonical+'）'}。调用按服务商价格计费，超时重试可能重复计费。</strong>}
          </div>
        </>}
        <div className="book-links">
          {running && <button className="btn" disabled={busy} onClick={()=>act('stop')}>暂停处理</button>}
          {canRun && !editing && <>
            <button className="btn btn--primary" disabled={busy || (!retryScan && blocked)} onClick={()=>act('run')}>
              {retryScan?'重试本地校对':'确认外发并生成 CPT 和 SFT'}
            </button>
            {!retryScan && pending>0 && <button className="btn" disabled={busy||blocked} onClick={()=>act('review')}>仅确认外发复核</button>}
          </>}
        </div>
      </div>
    </aside>
  </>;
}

export function BookPanel({open,refresh}:{open?:{id:string};refresh:()=>void}) {
  const [jobs,setJobs]=useState<BookJob[]>([]);
  const [selected,setSelected]=useState('');
  const [error,setError]=useState('');
  const [revision,setRevision]=useState(0);
  const latest=useRef(refresh);
  latest.current=refresh;
  const job=jobs.find(j=>j.id===selected);
  useEffect(()=>{if(open)setSelected(open.id);},[open]);
  useEffect(()=>{
    let closed=false;
    let timer:number;
    let activeIds=new Set<string>();
    const load=async()=>{
      try {
        const {jobs:rows}=await api.bookJobs();
        if (closed) return;
        setJobs(rows);setError('');
        if (rows.some(j=>activeIds.has(j.id)&&j.status==='done')) latest.current();
        activeIds=new Set(rows.filter(active).map(j=>j.id));
        if (activeIds.size) timer=window.setTimeout(load,2300);
      } catch(e){if(!closed)setError((e as Error).message);}
    };
    void load();
    return ()=>{closed=true;window.clearTimeout(timer);};
  },[open,revision]);
  return <>
    {error && <button className="btn" onClick={()=>setRevision(n=>n+1)}>重新读取任务 · {error}</button>}
    {!!jobs.length && <section className="book-jobs" aria-label="我的整本处理任务">
      <h3 className="field-label">我的整本处理任务</h3>
      {jobs.map(j=><button className="book-row" key={j.id} onClick={()=>{setSelected(j.id);setRevision(n=>n+1);}}>
        <span>{j.name}</span><span>{label[j.status]}</span>
      </button>)}
    </section>}
    {job && <BookDrawer key={job.id} job={job} close={()=>setSelected('')} update={next=>{
      setJobs(prev=>prev.map(j=>j.id===next.id?next:j));setRevision(n=>n+1);
      if(next.status==='done') latest.current();
    }}/>}
  </>;
}
