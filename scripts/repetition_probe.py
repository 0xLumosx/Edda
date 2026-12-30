"""Offline Qwen3 fixed-batch ablations. Seeded results are comparable for the same batch shape."""
import argparse
import contextlib
import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                  HF_HUB_DISABLE_PROGRESS_BARS="1", EDDA_INFER_QUANT="4bit")
parser = argparse.ArgumentParser()
parser.add_argument("--base", required=True)
parser.add_argument("--adapter", default="")
parser.add_argument("--worker", default=str(Path(__file__).resolve().parents[1] / "worker"))
parser.add_argument("--cases", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--seeds", type=int, nargs="+", default=[42,137])
parser.add_argument("--batch", type=int, default=6)
parser.add_argument("--scale", type=float, default=0.65)
parser.add_argument("--modes", nargs="+", choices=["raw","write","scale"],default=["raw","write"])
parser.add_argument("--max-tokens", type=int, default=915)
parser.add_argument("--temperature", type=float, default=.78)
parser.add_argument("--budget", type=int, default=2400)
parser.add_argument("--min-free", type=int, default=28000)
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--limit", type=int, default=1000)
args=parser.parse_args()
sys.path.insert(0, str(Path(args.worker).resolve()))
import torch
from inference_engine import EddaInferenceEngine,CreativeDecodingProcessor
from transformers import LogitsProcessorList,StoppingCriteria,StoppingCriteriaList

torch.set_num_threads(3)
free=lambda:int(torch.cuda.mem_get_info()[0]/1024**2)
if free()<args.min_free: raise RuntimeError("GPU busy")
start=time.monotonic()
def guard():
    while True:
        if free()<max(1024,args.min_free-17920) or time.monotonic()-start>args.budget:
            print("Time or memory limit",flush=True)
            os._exit(4)
        time.sleep(1)
threading.Thread(target=guard,daemon=True).start()
cases=json.load(open(args.cases))[args.start:args.start+args.limit]
eng=EddaInferenceEngine()
eng.active_model_path=args.base
eng.load()
if args.adapter: eng.mount_adapter("trial",Path(args.adapter).resolve())
model=eng.model
model.eval()
tok=eng.tokenizer
tok.padding_side="left"
tok.pad_token_id=tok.pad_token_id or tok.eos_token_id
single_seed=lambda s: torch.manual_seed(s)
hard_ids=eng._collect_hard_exempt_ids()
breakers=eng._collect_dry_breaker_ids()
exempt=eng._collect_presence_exempt_ids()
class PerItemMax(StoppingCriteria):
    def __init__(self,prefix,caps):
        self.n=prefix
        self.limit=torch.tensor(caps,device=model.device)
    def __call__(self,input_ids,scores,**kw):
        return input_ids.shape[1]-self.n>=self.limit

with open(args.output,'x',encoding='utf8') as log:
    for mode in args.modes:
        scale=(1 if mode=='raw' else args.scale) if args.adapter else 0
        if args.adapter:
            model.set_adapter('trial')
            eng._apply_adapter_scale('trial',scale)
            model.eval()
        for seed in args.seeds:
            for p in range(0,len(cases),args.batch):
                items=cases[p:p+args.batch]
                prompts=[tok.apply_chat_template(c['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False) for c in items]
                t=tok(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to(model.device)
                n=t.input_ids.shape[1]
                caps=[min(c['maxTokens'],args.max_tokens) for c in items]
                opts=dict(max_new_tokens=max(caps),do_sample=True,temperature=args.temperature,top_p=.9,top_k=0,
                          pad_token_id=tok.pad_token_id, stopping_criteria=StoppingCriteriaList([PerItemMax(n,caps)]))
                if mode=='write':
                    opts['logits_processor']=LogitsProcessorList([CreativeDecodingProcessor(n,.15,1.,.8,.06,exempt,hard_ids,breakers)])
                then=time.monotonic()
                single_seed(seed)
                with torch.inference_mode(): ys=model.generate(**t,**opts)[:,n:].tolist()
                for c,ids,cap in zip(items,ys,caps):
                    length=next((i for i,v in enumerate(ids) if v in (tok.eos_token_id,tok.pad_token_id)),len(ids))
                    out=tok.decode(ids[:length],skip_special_tokens=True).strip()
                    row=dict(name=c['name'],seed=seed,mode=mode,scale=scale,batch=args.batch,model=Path(args.adapter or args.base).name,
                             n=length,reason='limit' if length>=cap else 'stop',out=out)
                    print(json.dumps(row,ensure_ascii=False),file=log,flush=True)
                print(mode, seed, p+len(items),len(cases),len(ys[0]),round(time.monotonic()-then,2),free(),flush=True)
print("DONE",round(time.monotonic()-start,2))
