import {EventEmitter} from 'node:events';
export const primary='wk_colab_l4_fixture',partner='wk_fixture4090';
const {workerHub:hub}=await import('../server/workerHub.mjs');
const model='Qwen/Qwen3-14B';
export function connect(t,id,onStart,overrides={}) {
  const ws=new EventEmitter(),sent=[];
  const send=msg=>ws.emit('message',Buffer.from(JSON.stringify(msg)));
  const done=(requestId,content)=>{
    send({type:'infer_chunk',requestId,content});
    send({type:'infer_done',requestId,finishReason:'stop',plotEngine:'vllm',plotBatch:4});
  };
  ws.readyState=1;
  ws.ping=()=>{};
  ws.terminate=()=>{if(ws.readyState===1){ws.readyState=3;ws.emit('close');}};
  ws.send=text=>{
    const msg=JSON.parse(text);
    if(msg.type==='infer_start'){sent.push(msg);onStart?.(msg,done);}
  };
  hub.handleWorkerSocket(ws);
  send({type:'register',workerId:id,role:'infer',name:id,baseModel:model,plotBatch:4,plotEngine:'vllm',
    gpuName:id===primary?'NVIDIA L4':'NVIDIA GeForce RTX 4090',status:'idle',...overrides});
  t.after(ws.terminate);
  return {ws,sent,send,done};
}
