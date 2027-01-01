"""Offline scheduling tests. No SSH, live Colab sessions or user data."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

path=Path(__file__).resolve().parents[1]/'scripts'/'colab_pool.py'
spec=importlib.util.spec_from_file_location('pool',path)
pool=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)


class Sim(pool.Pool):
    def __init__(self):
        super().__init__({'batch':'one','anchor':'4090','key':'unused','prefix':'fixture','colab':'unused'},
                         Path(tempfile.mkdtemp(prefix='DELETABLE-colab-test-'))/'state.json')
        self.live={}
        self.ids=['4090']
        self.available=[]
        self.issued=[]
        self.starts=[]
        self.ok=True
        self.waiting=False
        self.phase='active'
        self.deny=set()
        self.serial=0
        self.ambiguous=set()

    def ctl(self,add=(),retired=()):
        assert '4090' not in retired
        assert set(add)<=set(self.available)
        self.ids=[w for w in self.ids if w not in retired]+list(add)
        assert len(self.ids)==len(set(self.ids))
        assert self.ids[0]=='4090'
        return dict(phase=self.phase,selected=self.ids,online=['4090']+self.available,
                    ready=[dict(id=w,inFlight=4,completed=9) for w in self.ids if w=='4090' or w in self.available],
                    draft={'waiting':self.waiting},available=self.available)

    def inventory(self):
        return self.live,self.ok

    def allocate(self,gpu):
        self.issued.append(gpu)
        if gpu in self.deny:
            return 'http_503'
        self.live[self.name(gpu)]=(gpu,str(self.serial))
        if gpu in self.ambiguous:
            raise subprocess.TimeoutExpired('fixture',1)
        return 'allocated'

    def attach(self,gpu):
        self.starts.append(gpu)
        worker='wk_colab_'+gpu.lower()+'_'+str(self.serial)
        self.available.append(worker)
        return worker


class PoolTests(unittest.TestCase):
    def setUp(self):
        sleep=patch.object(pool.time,'sleep',return_value=None)
        sleep.start()
        self.addCleanup(sleep.stop)
        self.sim=Sim()

    def test_one_card_after_lost_reply_and_reuse(self):
        s=self.sim
        s.ids.extend(['4090-2','4090-3'])
        s.ambiguous={'A100'}
        s.reconcile()
        self.assertEqual(s.starts,['A100'])
        self.assertEqual(len(s.ids),4)
        self.assertEqual(s.state['cards']['A100']['status'],'serving')
        s.reconcile()
        self.assertEqual(s.issued,['A100'])
        self.assertEqual(s.starts,['A100'])

    def test_unconfirmed_stops_fallback(self):
        with patch.object(self.sim,'allocate',side_effect=subprocess.TimeoutExpired('fixture',1)) as issue:
            self.sim.reconcile()
            issue.assert_called_once_with('A100')

    def test_third_choice_and_full_queue(self):
        s=self.sim
        s.deny={'A100','H100'}
        s.ids+=['4090-2','4090-3','4090-4']
        s.reconcile()
        self.assertFalse(s.issued)
        s.ids.pop()
        s.reconcile()
        self.assertEqual(s.issued,['A100','H100','L4'])
        self.assertEqual(s.starts,['L4'])
        self.assertEqual(s.ids[:3],['4090','4090-2','4090-3'])

    def test_expired_and_replaced_without_interrupting_survivors(self):
        s=self.sim
        s.ids+=['4090-2','4090-3']
        s.deny={'A100','H100'}
        s.reconcile()
        old=set(s.ids)
        worker=s.state['cards']['L4']['worker']
        s.available.remove(worker)
        del s.live[s.name('L4')]
        s.serial+=1
        s.reconcile()
        self.assertEqual(len(s.ids),4)
        self.assertEqual(set(s.ids)&old,old-{worker})
        self.assertEqual(s.starts[1:],['L4'])

    def test_failed_request_and_new_worker_on_existing_assignment(self):
        s=self.sim
        s.deny={'L4','A100'}
        s.reconcile()
        self.assertEqual(len(s.ids),2)
        self.assertEqual(s.state['cards']['A100']['status'],'http_503')
        s.available.clear()
        s.reconcile()
        self.assertEqual(s.issued.count('H100'),1)
        self.assertEqual(s.starts.count('H100'),2)
        self.assertEqual(len(s.ids),2)

    def test_no_other_session_no_calls_during_pause(self):
        s=self.sim
        s.live={'someone':('L4','not-owned'),s.name('H100'):('H100','foreign')}
        for phase in ['finished','paused','waiting','changed']:
            s.phase=phase
            s.reconcile()
        s.phase='active'
        s.waiting=True
        s.reconcile()
        s.waiting=False
        s.ok=False
        s.reconcile()
        self.assertFalse(s.issued or s.starts)
        s.ok=True
        s.reconcile()
        self.assertFalse(s.issued or s.starts)

    def test_bad_inventory_aborts(self):
        self.assertEqual(pool.sessions('[colab] No active sessions found on server.'),{})
        self.assertEqual(pool.quota('Current balance: 1.2\nActive assignments: 2'),(True,2))
        with self.assertRaises(ValueError):
            pool.sessions('unauthorized')
        rows=pool.sessions('[test] gpu | Hardware: A100 | Shape: Standard | Variant: GPU')
        self.assertEqual(rows['test'][0],'A100')
        self.assertEqual(pool.plan('A100','test',{'issued':True,'endpoint':'other'},rows),'unrecognized')

    def test_timer_does_not_duplicate_with_overlap_or_end(self):
        m=self.sim
        config=m.path.parent/'config.json'
        config.write_text(pool.json.dumps(m.cfg))
        with patch.object(pool.sys,'argv',['test','--config',str(config)]), \
             patch.object(pool.Pool,'reconcile',autospec=True) as reconcile, \
             patch.object(pool.time,'time',return_value=3600) as clock:
            pool.main()
            clock.return_value+=1799
            pool.main()
            self.assertEqual(reconcile.call_count,1)
            clock.return_value+=1
            pool.main()
            self.assertEqual(reconcile.call_count,2)
            state=pool.json.loads(m.path.read_text())
            state['phase']='finished'
            m.path.write_text(pool.json.dumps(state))
            clock.return_value+=1800
            pool.main()
            self.assertEqual(reconcile.call_count,2)


if __name__=='__main__':
    unittest.main()
