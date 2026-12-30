"""Offline check using exactly the worker's dataset construction and chat prefix."""
import json
import os
import sys
from pathlib import Path
os.environ.update(TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
from transformers import AutoTokenizer
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "worker"))
from trainer_engine import _load_records, _work_partitions, _build_causal_datasets, _probe_loop

root=Path(sys.argv[1])
tok=AutoTokenizer.from_pretrained(sys.argv[2], local_files_only=True)
assert _probe_loop('“这不可能！”陈默说。\n“这不可能！”林启说。\n'*2)
assert _probe_loop(''.join('他伸手摸了摸自己的'+x+'，发现那里有些热。' for x in '耳口眼鼻手'))
assert _probe_loop(('长段的文字。'*23)*2)
assert not _probe_loop('“怎么样？”他问。“还好。”她说。')
works=None
stage_rows={}
for stage,fmt,limit in [('cpt','text_cpt',2048),('sft','messages',1800)]:
    rows=_load_records(root/(stage+'.jsonl'))
    plan=rows[0]["edda"]
    if works is not None:
        assert (plan['works'],plan['plan'])==works
    works=(plan['works'],plan['plan'])
    split=_work_partitions(rows,plan)
    stage_rows[stage]=split
    for partition,items in split.items():
        ds,_,stats=_build_causal_datasets(items,fmt,stage,tok,limit,stage=='cpt',False,0,42)
        if stage=='sft':
            assert len(ds)==stats["budget_verified"]==len(items) and not stats["truncated_count"]
            assert {r['edda']['task'] for r in items}>={'opening','single','middle','ending'}
            for t in ds:
                assert tok.eos_token_id in t['labels'][-3:] and t['labels'][0]==-100
        print(stage,partition,len(items),len(ds),sum(len(t['input_ids']) for t in ds), max(len(t['input_ids']) for t in ds))
import re,unicodedata
def norm(s):
    return re.sub(r'\s','',unicodedata.normalize('NFKC',s))
cpt={k:''.join(('\0' if t.get('gapBefore') else '')+norm(t['text']) for t in rs)
     for k,rs in stage_rows['cpt'].items()}
for split,rs in stage_rows['sft'].items():
    for r in rs:
        if r['edda']['task']=='replay':
            continue
        y=norm(r['messages'][-1]['content'])
        assert y in cpt[split]
        assert y not in cpt['validation' if split=='train' else 'train']
print("PASS isolated works, validation, chat prefix, complete EOS, all four roles")
