import {db} from './db.mjs';
import {sftQueue} from './sftQueue.mjs';
import {boundIds,plotLabel,colabGpu,rtx4090,readyPlotNode,scheduledWorkers,plotCapacity} from './plotRouting.mjs';

const conflict=message=>Object.assign(Error(message),{status:409});

function available(hub) {
  return hub.listOnlineInferenceWorkers().filter(readyPlotNode);
}

export function selectPlotPair(hub,primary,partner) {
  const nodes=available(hub);
  const colab=nodes.find(w=>w.id===primary && colabGpu(w));
  const extra=nodes.find(w=>w.id===partner && rtx4090(w));
  if(!colab || !extra || primary===partner || colab.baseModel!==extra.baseModel)
    throw conflict('请选择已就绪、使用相同底座的 Colab 和 RTX 4090 推理节点。');
  return {workerId:colab.id,partnerId:extra.id,plotModel:colab.baseModel};
}

// Only administrators receive worker IDs and the current batch binding.
// A model switch, training run or disconnected socket makes a card ineligible.
export function plotBatchSettings(hub) {
  const nodes=available(hub);
  const option=w=>({id:w.id,name:w.name,model:w.baseModel});
  const books=sftQueue.scheduledBooks();
  const schedule=books[0]?.schedule;
  return {
    primary:nodes.filter(colabGpu).map(option),
    partners:nodes.filter(rtx4090).map(option),
    active:schedule && {
      batchId:schedule.batchId,workerId:schedule.workerId,partnerId:schedule.partnerId||null,
      model:schedule.plotModel,count:books.length,
      selected:boundIds(schedule).map(id=>({id,label:plotLabel(id)})),
      ready:scheduledWorkers(hub.listOnlineInferenceWorkers(),schedule).map(w=>({
        id:w.id,inFlight:w.plotInFlight||0,limit:plotCapacity(w),completed:w.plotFinished||0,
      })),
    },
  };
}

// Existing deployments send only a pair. Explicit list updates also let the
// operator replace an expired Colab runtime without stopping the other cards.
function requestedNodes(current,body,hub) {
  const old=boundIds(current);
  if(body.nodeIds===undefined) {
    if(old.length>2 || (current.partnerId||null)!==body.previousPartnerId)
      throw conflict('节点列表已变更，请刷新后再试。');
    return body.partnerId===null?{partnerId:null}:selectPlotPair(hub,current.workerId,body.partnerId);
  }
  const ids=body.nodeIds;
  if(JSON.stringify(body.previousNodeIds)!==JSON.stringify(old))
    throw conflict('节点列表已变更，请刷新后再试。');
  if(!Array.isArray(ids) || ids.length<1 || ids.length>4 || new Set(ids).size!==ids.length)
    throw conflict('请选择 1 至 4 个不同的推理节点。');
  const nodes=available(hub).filter(w=>colabGpu(w)||rtx4090(w));
  const plotModel=current.plotModel || nodes.find(w=>w.id===current.workerId)?.baseModel;
  if(!plotModel || !ids.every(id=>nodes.some(w=>w.id===id && w.baseModel===plotModel) ||
      old.includes(id) && !nodes.some(w=>w.id===id)) ||
      !ids.some(id=>nodes.some(w=>w.id===id && w.baseModel===plotModel)))
    throw conflict('新节点必须就绪并使用本批底座，请至少保留一个可用节点。');
  return {workerId:ids[0],partnerId:ids[1]||null,additionalIds:ids.slice(2),plotModel};
}

export function changePlotPair(user,body,hub) {
  if(user.role!=='admin')throw Object.assign(Error('仅管理员可选择提炼节点'),{status:403});
  const entries=sftQueue.scheduledBooks();
  const current=entries[0]?.schedule;
  if(!current || !body || current.batchId!==body.batchId || current.workerId!==body.workerId)
    throw conflict('队首批次或提炼节点已变更，请刷新后再试。');
  const next=requestedNodes(current,body,hub);
  if(next.plotModel && current.plotModel && next.plotModel!==current.plotModel)
    throw conflict('提炼底座已变更，请先恢复原底座。');

  // Update the saved requests before publishing the new binding to the live
  // closures. No controller, paid-review deadline or queue position changes.
  const read=db.prepare('SELECT request FROM dataset_queue WHERE task=? AND parked=0');
  const save=db.prepare('UPDATE dataset_queue SET request=? WHERE task=? AND parked=0');
  db.exec('BEGIN IMMEDIATE');
  try {
    for(const {key} of entries) {
      const row=read.get(key);
      const req=row && JSON.parse(row.request);
      if(req?.op!=='confirm' || req.schedule?.batchId!==current.batchId ||
        JSON.stringify(boundIds(req.schedule))!==JSON.stringify(boundIds(current)) || req.schedule.plotModel!==current.plotModel)
        throw conflict('处理队列已更新，请重新核对。');
      Object.assign(req.schedule,next);
      save.run(JSON.stringify(req),key);
    }
    db.exec('COMMIT');
  } catch(err) {db.exec('ROLLBACK');throw err;}
  for(const entry of entries)Object.assign(entry.schedule,next);
  hub.plotSlots?.pump();
  hub.broadcastToAll('datasets_changed',{action:'updated',datasetIds:[],ts:Date.now()});
  return plotBatchSettings(hub);
}
