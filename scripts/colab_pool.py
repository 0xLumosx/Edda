"""One Edda batch, at most one private Colab GPU across all models, no purchases.

Run periodically under the account with Colab CLI access. Config and receipts
live outside the checkout. Only names issued by this helper can receive a
worker. No session is stopped here, including after the book queue finishes.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

GPUS = ('A100', 'H100', 'L4')
ATTACH = Path(__file__).with_name('colab_infer.py')


def sessions(text):
    rows = {}
    for line in text.splitlines():
        m = re.match(r'^\[([^]]+)\]\s+(\S+) \| Hardware: ([^|]+?) \|', line)
        if m:
            name, endpoint, model = m.groups()
            if name in rows and name != '?':
                raise ValueError('ambiguous Colab session')
            # The CLI may also list assignments without a local session.
            key = name if name != '?' else '?'+endpoint
            rows[key] = (model.upper(), hashlib.sha256(endpoint.encode()).hexdigest())
    if not rows and 'No active sessions found on server.' not in text:
        raise ValueError('unrecognized session list')
    return rows


def quota(text):
    balance = re.search(r'Current balance:\s*([\d.]+)', text)
    count = re.search(r'Active assignments:\s*(\d+)', text)
    if not balance or not count:
        raise ValueError('cannot verify Colab usage')
    return float(balance[1]) > 0, int(count[1])


def plan(gpu, name, saved, live):
    if name in live:
        model, stamp = live[name]
        if not saved.get('issued') or model != gpu or saved.get('endpoint', stamp) != stamp:
            return 'unrecognized'
        return 'reuse'
    if any(kind == gpu for kind, _ in live.values()):
        return 'other_session'
    return 'allocate'


def active_work(snap):
    return snap['phase'] == 'active' and not (snap.get('draft') or {}).get('waiting')


def safe_run(args, timeout, check=True):
    env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES='0', COLAB_CLI_REQUEST_TIMEOUT='120')
    proc = subprocess.run(args, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=timeout, text=True)
    if check and proc.returncode:
        # Never copy SSH banners, session details or authentication material into logs.
        raise RuntimeError('external command failed')
    return proc


class Pool:
    def __init__(self, cfg, path):
        self.cfg, self.path = cfg, path
        self.colab = cfg['colab']
        self.key = os.path.expanduser(cfg['key'])
        self.state = json.loads(path.read_text()) if path.exists() else {
            'batch': cfg['batch'], 'cards': {gpu: {} for gpu in GPUS},
        }
        if self.state['batch'] != cfg['batch']:
            raise ValueError('batch receipt mismatch')

    def save(self):
        tmp = self.path.with_suffix('.partial')
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2))
        tmp.replace(self.path)

    def ctl(self, add=(), retired=()):
        payload = dict(batch=self.cfg['batch'], anchor=self.cfg['anchor'], add=add, retired=retired)
        remote = 'cd ~/Edda && ' + shlex.join([self.cfg['node'], 'scripts/colab_queue.mjs', json.dumps(payload)])
        args = ['ssh', '-i', self.key, '-oBatchMode=yes', '-oConnectTimeout=10',
                '-oIdentitiesOnly=yes', '-oStrictHostKeyChecking=yes', '-oClearAllForwardings=yes',
                self.cfg['controller'], remote]
        reply = safe_run(args, 35).stdout
        return json.loads(next(line for line in reply.splitlines() if line.startswith('{"phase":')))

    def name(self, gpu):
        return self.cfg['prefix'] + '-' + gpu.lower()

    def allocate(self, gpu):
        r = safe_run([self.colab, 'new', '-s', self.name(gpu), '--gpu', gpu], 155, check=False)
        if not r.returncode:
            return 'allocated'
        http = re.search(r'HTTP (\d{3})', r.stdout)
        if http:
            return 'http_' + http[1]
        if 'refused' in r.stdout or 'rejected' in r.stdout:
            return 'unavailable'
        return 'allocation_unconfirmed'

    def attach(self, gpu):
        # Query only our own private runtime. The worker derives its ID from
        # the same hostname. Never enroll a different user's matching GPU.
        name = self.name(gpu)
        probe = """import os,socket
from pathlib import Path
try:
    pid=int(Path('/content/edda/worker.pid').read_text())
    os.kill(pid,0)
    running=True
except (ValueError,OSError):
    running=False
print('EDDA_PROBE',socket.gethostname()[:12],int(running))"""
        remote = [self.colab, 'ssh', '-s', name, '-i', self.key, '--',
                  'python3 -c '+shlex.quote(probe)]
        output = safe_run(remote, 110).stdout
        found = re.search(r'EDDA_PROBE ([a-zA-Z0-9_-]{1,12}) ([01])', output)
        if not found:
            raise RuntimeError('unknown runtime')
        if found[2] == '0':
            if not active_work(self.ctl()):
                raise RuntimeError('inactive batch')
            safe_run([sys.executable, '-B', str(ATTACH), name, self.cfg['server'], '--gpu', gpu,
                      '--controller', self.cfg['controller'], '--key', self.key], 1000)
        return 'wk_colab_' + gpu.lower() + '_' + found[1]

    def inventory(self):
        live = sessions(safe_run([self.colab,'sessions'], 65).stdout)
        ok, count = quota(safe_run([self.colab,'usage'], 65).stdout)
        if count != len(live):
            raise ValueError('Colab assignments changed during inventory')
        return live, ok

    def bind(self, snap, retired):
        cards = self.state['cards']
        old = snap['selected']
        candidates = [r['worker'] for r in cards.values() if r.get('worker') in snap['available']
                      and r['worker'] not in old and r.get('status') in ('loading','pending')]
        remove = [w for w in retired if w in old and w not in snap['online']]
        capacity = 0 if any(w.startswith('wk_colab_') and w not in remove for w in old) else 1
        candidates = candidates[:max(0,min(capacity,4-len(old)+len(remove)))]
        if not candidates and not remove:
            return snap
        # A live 4090 is never removed. Ignore a stale snapshot if the server
        # lost its last usable node while we were waiting for registration.
        if not candidates and not any(w['id'] not in remove for w in snap['ready']):
            return snap
        return self.ctl(candidates,remove)

    def observe(self, snap):
        if snap['phase']!='active':
            return False
        ready={w['id']:w for w in snap['ready']}
        waiting=False
        for card in self.state['cards'].values():
            wid=card.get('worker')
            if not wid:
                continue
            if wid not in snap['selected']:
                if card['status'] in ('loading','pending'):
                    waiting=True
                else:
                    card['status']='not_selected'
                continue
            node=ready.get(wid)
            if not node:
                card['status']='loading'
                waiting=True
                continue
            card.update(completed=node['completed'],inFlight=node['inFlight'])
            if node['completed']:
                card['status']='serving'
            else:
                card['status']='processing' if node['inFlight'] else 'ready'
                waiting=True
        return waiting

    def reconcile(self):
        snap=self.ctl()
        self.state['phase']=snap['phase']
        if snap['phase']!='active':
            return
        cards=self.state['cards']
        live,ok=self.inventory()
        requests=[]
        retired=set()
        for gpu,card in cards.items():
            name=self.name(gpu)
            action=plan(gpu,name,card,live)
            if action=='reuse':
                continue
            if card.get('worker') in snap['online']:
                card['status']='online'
                continue
            if action=='unrecognized':
                card['status']=action
                continue
            if card.get('worker'):
                card['retired']=card.pop('worker')
            for key in ('endpoint','completed','inFlight'):
                card.pop(key,None)
            if action!='allocate':
                card['status']=action
            elif not ok or not active_work(snap):
                card['status']='no_balance' if not ok else 'waiting_for_scenes'
            else:
                requests.append(gpu)
        # Old receipts may have a different order. A confirmed denial is the
        # only reason to try the next model. Re-read server inventory even if
        # the response was lost or the CLI reported a capacity error.
        removed={c.get('retired') for c in cards.values()}
        reserved=[w for w in snap['selected'] if w not in removed]
        for gpu in GPUS:
            if gpu not in requests:
                continue
            card=cards[gpu]
            if live or any(w.startswith('wk_colab_') for w in reserved+snap['online']):
                card['status']='occupied'
                continue
            if len(reserved)>=4 or not ok:
                card['status']='full' if ok else 'no_balance'
                continue
            card.update(issued=True,status='requesting',attempt=int(time.time()))
            self.save()
            try:
                card['status']=self.allocate(gpu)
            except (RuntimeError,subprocess.TimeoutExpired):
                card['status']='allocation_unconfirmed'
            self.save()
            live,ok=self.inventory()
            if card['status'] not in ('http_503','unavailable'):
                break
        self.save()
        snap=self.ctl()
        if snap['phase']!='active':
            self.state['phase']=snap['phase']
            return
        deadline=time.monotonic()+1450
        with ThreadPoolExecutor(max_workers=1) as pool:
            jobs={}
            for gpu,card in cards.items():
                if card.get('retired'):
                    retired.add(card['retired'])
                name=self.name(gpu)
                if plan(gpu,name,card,live)!='reuse':
                    continue
                card['endpoint']=live[name][1]
                if card.get('worker') in snap['online']:
                    continue
                if jobs or any(w.startswith('wk_colab_') and w!=card.get('worker')
                               for w in reserved+snap['online']) or len(reserved)>=4 and card.get('worker') not in reserved:
                    card['status']='occupied'
                    continue
                if ok:
                    card['status']='starting'
                    jobs[pool.submit(self.attach,gpu)]=gpu
            self.save()
            while True:
                for job in list(jobs):
                    if job.done():
                        card=cards[jobs.pop(job)]
                        try:
                            card.update(worker=job.result(),status='loading')
                        except (RuntimeError,ValueError,OSError,subprocess.TimeoutExpired):
                            card['status']='attach_failed'
                        self.save()
                needs_binding=any(c.get('worker') and c.get('status') in ('pending','loading') for c in cards.values())
                if retired or needs_binding:
                    snap=self.bind(snap,retired)
                if snap['phase']!='active':
                    break
                for card in cards.values():
                    if card.get('retired') not in snap['selected']:
                        card.pop('retired',None)
                retired.intersection_update(snap['selected'])
                waiting=self.observe(snap)
                self.state['phase']=snap['phase']
                self.state['lastProgress']={k:snap.get(k) for k in ['count','stage','progress','total','kept']}
                self.save()
                if not jobs and not waiting:
                    break
                if time.monotonic()>=deadline or (not jobs and not active_work(snap)):
                    break
                time.sleep(10)
                snap=self.ctl()
                if snap['phase']!='active':
                    self.state['phase']=snap['phase']
                    break


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--status',action='store_true',help='Read current batch and last receipts without allocating')
    args=parser.parse_args()
    os.umask(0o077)
    cfg=json.loads(args.config.read_text())
    path=args.config.parent/'state.json'
    with (args.config.parent/'pool.lock').open('a') as lock:
        if not args.status:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                return
        pool=Pool(cfg,path)
        if args.status:
            print(json.dumps(dict(receipt=pool.state,live=pool.ctl()),ensure_ascii=False))
            return
        now=int(time.time())
        if pool.state.get('phase')=='finished' or now//60 < pool.state.get('nextMinute',0):
            return
        pool.state.update(lastRun=now,nextMinute=now//60+30)
        pool.state.pop('error',None)
        pool.save()
        try:
            pool.reconcile()
        except Exception as error:
            pool.state['error']=type(error).__name__
        pool.state['finishedAt']=int(time.time())
        pool.save()
        print(json.dumps({'ts':now,'phase':pool.state.get('phase'),'error':pool.state.get('error'),
                          'status':{gpu:r.get('status') for gpu,r in pool.state['cards'].items()}}))
        if pool.state.get('error'):
            raise SystemExit(1)


if __name__=='__main__':
    main()
