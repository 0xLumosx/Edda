import {db} from './db.mjs';
import {queueEntries,forgetQueueEntry,pausedSnapshot} from './datasetQueueState.mjs';
import {restoreBook,resumePausedBook} from './bookJobs.mjs';
import {activeSynthJobs,submitSft} from './sftJobs.mjs';
import {randomUUID} from 'node:crypto';
import {colabGpu} from './plotRouting.mjs';
import {selectPlotPair} from './plotBatchSettings.mjs';

const userById=db.prepare('SELECT id,display_name AS displayName,role FROM users WHERE id=?');

function replayDataset(task,saved,user,workerHub) {
  if(!task.startsWith('dataset:') || saved.op!=='dataset' ||
    !['worker','editor_api'].includes(saved.params?.provider)) throw Error('请重新确认提炼渠道');
  submitSft({items:[{id:task.slice(8),outputName:saved.outputName}],params:saved.params,user,workerHub,recovery:saved});
}

// Use only the order and requests saved by the server. The revision binds the
// click to the rows on screen. No yield between checking it and re-admission.
export function resumePausedQueue(actor,body,workerHub) {
  const team=body?.scope==='team';
  if(!team && body?.scope!=='mine') throw Object.assign(Error('请指定恢复范围'),{status:400});
  if(team && actor.role!=='admin') throw Object.assign(Error('只有管理员可以恢复团队队列'),{status:403});
  const {rows,revision,channel}=pausedSnapshot();
  if(body.revision!==revision) throw Object.assign(Error('暂停队列或复核渠道已变化，请核对刷新后的列表'),{status:409});
  const selected=rows.filter(r=>team || r.owner===actor.id);
  let schedule;
  if(body.colabUntil!==undefined || body.plotPair!==undefined) {
    const until=body.colabUntil;
    if(actor.role!=='admin')throw Object.assign(Error('仅管理员可指定提炼节点'),{status:403});
    if(until!==undefined && (!Number.isSafeInteger(until) || until<=Date.now() || until-Date.now()>86400000))
      throw Object.assign(Error('请管理员选择接下来 24 小时内的暂停时间'),{status:400});
    if(selected.some(r=>!r.task.startsWith('book:') || !['confirm',undefined].includes(JSON.parse(r.request).op)))
      throw Object.assign(Error('定时处理仅支持整本提炼队列'),{status:400});
    if(body.plotPair!==undefined) {
      const chosen=selectPlotPair(workerHub,body.plotPair?.workerId,body.plotPair?.partnerId);
      schedule={...chosen,until,batchId:randomUUID()};
    } else {
      const nodes=workerHub.listOnlineInferenceWorkers().filter(w=>colabGpu(w) && w.status==='idle' && !w.activeRunId && !w.activeModelKey);
      if(nodes.length!==1)throw Object.assign(Error('请保留一台已就绪的 Colab 推理节点，或指定协作节点'),{status:409});
      schedule={until,workerId:nodes[0].id,batchId:randomUUID()};
    }
  }
  if(selected.some(r=>r.request==='{}') && (body.consent!==true || !channel || body.channelVersion!==channel.version))
    throw Object.assign(Error('请核对 DeepSeek 渠道、外发范围和费用提示'),{status:409});
  const skipped=[];
  for(const row of selected) {
    try {
      const owner=userById.get(row.owner);
      if(!owner) throw Error('提交账号已变更');
      const request=JSON.parse(row.request);
      if(row.task.startsWith('book:')) resumePausedBook(row.id,owner,request,workerHub,body,schedule);
      else replayDataset(row.task,request,owner,workerHub);
    } catch(err) {
      // Do not expose filesystem paths, manuscript excerpts or another user's options.
      const reason=err.code==='ENOENT'?'原件或断点文件缺失':
        err.message.includes('边界')?'作品边界需要核对':
        /提炼渠道|复核渠道|编辑脑|DeepSeek/.test(err.message)?'请核对复核或提炼渠道':
        /原文|底稿|副本|指纹|源数据集/.test(err.message)?'原件或训练副本有变化':'请提交人打开任务核对参数';
      skipped.push({name:row.name,reason});
    }
  }
  const accepted=selected.length-skipped.length;
  if(accepted) workerHub.broadcastToAll('datasets_changed',{action:'updated',datasetIds:[],ts:Date.now()});
  return {accepted,skipped};
}

// Called once after binding the server. Re-admit synchronously in saved order
// so an incoming HTTP request cannot jump ahead of the interrupted work.
export function restoreDatasetQueue(workerHub) {
  const blocked=new Set();
  for(const {task,owner,request} of queueEntries()) {
    const user=userById.get(owner);
    if(!user) {forgetQueueEntry(task);continue;}
    try {
      const saved=JSON.parse(request);
      if(task.startsWith('book:')) {
        const batch=saved.schedule?.batchId;
        const restored=restoreBook(task.slice(5),user,saved,workerHub,blocked.has(batch));
        if(batch && restored===false)blocked.add(batch);
        continue;
      }
      const id=task.slice(8);
      if(activeSynthJobs.has(id)) continue;
      replayDataset(task,saved,user,workerHub);
    } catch (err) {
      if(task.startsWith('dataset:')) {
        db.prepare(`UPDATE sft_receipts SET data=json_set(data,'$.status','failed','$.error',?),updated_at=?
          WHERE owner_id=? AND dataset_id=?`).run('未自动继续。'+err.message.slice(0,200),Date.now(),owner,task.slice(8));
      }
      forgetQueueEntry(task);
      console.warn('[dataset queue] skipped invalid entry',err.name);
    }
  }
}
