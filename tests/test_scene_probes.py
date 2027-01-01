import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"worker"))
import trainer_engine as engine


class TestSceneProbes(unittest.TestCase):
    def test_matrix_and_snapshots(self):
        def case(name):
            return dict(name=name,messages=[dict(role='system',content='test'),
                dict(role='user',content=name)],maxTokens=915)
        cb=engine.EddaTrainerCallback('run',lambda _:None,threading.Event(),None,'主试写',0,'sft_lora',
            probe=dict(**case('主试写'),mode='rewrite',suite={'seeds':[42,137],'cases':[case('a'),case('b')]}))
        cb.paired_probe=True
        seen=[]
        cb._sample_once=lambda *a: seen.append((cb.sample_prompt,cb.probe_seed,a[-1]))
        cb.run_suite(None,10,True)
        self.assertEqual(seen,[('主试写',137,True),('a',42,True),('a',137,True),('b',42,True),('b',137,True)])
        self.assertEqual((cb.sample_prompt,cb.probe_seed),('主试写',42))
        cb.snapshot_dir=Path(tempfile.mkdtemp(prefix='DELETABLE-edda-snaps-'))
        cb.snapshot_interval=2
        model=SimpleNamespace(save_pretrained=lambda dest,**kw: (Path(dest)/'ok').write_text('ok'))
        for step in range(1,10):
            cb.on_step_end(None,SimpleNamespace(global_step=step),None,model=model)
        self.assertEqual(sorted(f.name for f in cb.snapshot_dir.iterdir()),['step-4','step-6','step-8'])

    def test_optional_stride_and_last_step_dedup(self):
        def case(name):
            return dict(name=name,messages=[dict(role='system',content='test'),
                dict(role='user',content=name)],maxTokens=915)
        cb=engine.EddaTrainerCallback('run',lambda _:None,threading.Event(),None,'main',2,'sft_lora',
            probe=dict(**case('main'),mode='rewrite',suite={'interval':2,'seeds':[42,137],'cases':[case('other')]}))
        cb.paired_probe=True
        seen=[]
        def take(_,step,tag,paired):
            seen.append((step,cb.sample_prompt,cb.probe_seed,paired))
            return {'content':'test'}
        cb._sample_once=take
        for step in range(1,5):
            cb.on_step_end(None,SimpleNamespace(global_step=step),None,model=object())
        cb.run_suite(None,4,True)
        self.assertEqual([(i,txt,seed) for i,txt,seed,_ in seen if txt=='other'],[(4,'other',42),(4,'other',137)])
        self.assertEqual((cb.sample_prompt,cb.probe_seed),('main',42))
        cb.suite['interval']=0
        cb.on_step_end(None,SimpleNamespace(global_step=8),None,model=object())
        self.assertEqual(len([1 for i,txt,*_ in seen if txt=='other']),2)

    def test_loop(self):
        self.assertTrue(engine._probe_loop('“这不可能！”陈默说。“这不可能！”林启说。'*2))
        self.assertTrue(engine._probe_loop(''.join('他伸手摸了摸自己的'+x+'，发现那里有些凉。' for x in '下巴眼睛口')))
        self.assertFalse(engine._probe_loop('“先关回风。”许遥说。“关好了。”'))
