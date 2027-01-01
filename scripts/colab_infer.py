"""Attach an existing, private Colab L4, A100 or H100 to Edda for inference only.

Use a fresh runtime, or one previously prepared with this script. It never
allocates another GPU, buys compute, mounts Drive, or resumes a paused job.
The controller's worker credential goes over SSH stdin, not through a
notebook, the command line or Colab's execution history.
"""
import argparse
import io
import os
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
MODEL_REV = "40c069824f4251a91eefaf281ebe4c544efd3e18"
FILES = ("edda_worker.py", "inference_engine.py", "storage_client.py", "plot_batch.py")
PREPARE = r"""
set -eu
umask 077
mkdir -p /content/edda
cd /content/edda
if [ -f worker.pid ] && kill -0 "$(cat worker.pid)" 2>/dev/null; then
  echo 'The Edda process is already running.' >&2
  exit 1
fi
gpu=$(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader,nounits)
echo "$gpu"
echo "$gpu" | grep -Eq "^NVIDIA ${2}([- ][^,]*)?, [0-9]+$" && [ "$(echo "$gpu" | cut -d, -f2)" -lt 256 ] || exit 1
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
if [ ! -x venv/bin/python ]; then uv venv --python 3.12 venv; fi
uv pip install --quiet --python venv/bin/python torch==2.7.1 vllm==0.10.1.1 transformers==4.55.4 \
    tokenizers==0.21.4 huggingface-hub==0.34.4 peft==0.17.1 openai==1.109.1 \
    bitsandbytes==0.51.0 websockets==15.0.1
python3 - "$1" <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path
import json, sys
model = "Qwen/Qwen3-14B"
target = Path("models") / model
target.parent.mkdir(parents=True, exist_ok=True)
if not target.exists():
    target.symlink_to(snapshot_download(model, revision=sys.argv[1],
        allow_patterns=["*.json","*.safetensors","*.txt","*.jinja","*.model"], max_workers=4))
if target.resolve().name != sys.argv[1]:
    raise RuntimeError("Unexpected model revision")
shards = set(json.loads((target/"model.safetensors.index.json").read_text())["weight_map"].values())
if not shards or not all((target/name).is_file() for name in shards):
    raise RuntimeError("Incomplete model")
print("Verified model files:",len(shards))
PY
"""

# Run in a detached process so closing the operator's terminal does not
# interrupt a batch. Keep the service independent of the notebook kernel.
AGENT = """
import asyncio, os, sys
from edda_worker import EddaWorkerAgent
token = sys.stdin.readline().strip()
if not token:
    raise RuntimeError("Missing worker credential")
os.environ.update(EDDA_PREMOUNT_MODEL_DIRS='/content/edda/models', HF_HUB_OFFLINE='1',
    EDDA_INFER_QUANT='4bit', EDDA_VLLM_QUANT='4bit', EDDA_PLOT_BATCH='4',
    EDDA_PLOT_VLLM_PYTHON=sys.executable, VLLM_NO_USAGE_STATS='1', VLLM_USE_V1='0')
agent = EddaWorkerAgent(sys.argv[1], token, sys.argv[2], 'infer', 'transformers',
                         'Qwen/Qwen3-14B', 16384, '/content/edda/cache')
agent.worker_id = 'wk_colab_' + sys.argv[2].split()[-1].lower() + '_' + agent.worker_id.rsplit('_', 1)[-1]
async def serve():
    runner = asyncio.create_task(agent.run_forever())
    # Fail a broken preload instead of advertising an unusable worker forever.
    while not runner.done():
        await asyncio.sleep(5)
        if agent.status == 'error':
            raise RuntimeError('Edda inference engine failed')
    await runner

asyncio.run(serve())
"""
# Supervise only the real worker in an existing runtime. A lost WebSocket
# is handled by EddaWorkerAgent. Do not send dummy jobs or keepalive traffic.
SUPERVISOR = """
import subprocess, sys, time
credential = sys.stdin.buffer.readline()
if not credential.strip():
    raise RuntimeError('Missing worker credential')
failures = 0
while failures < 4:
    started = time.monotonic()
    child = subprocess.run([sys.executable, '-u', '-c', *sys.argv[1:]], input=credential)
    if child.returncode == 0:
        break
    if time.monotonic() - started > 600:
        failures = 0
    failures += 1
    if failures < 4:
        time.sleep(10 * failures)
"""

SPAWN = """
import os, subprocess, sys, time
from pathlib import Path
os.umask(0o077)
with open('worker.log','a') as log:
    proc = subprocess.Popen([sys.executable,'-u','-c',*sys.argv[1:]],stdin=sys.stdin,
                            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
Path('worker.pid').write_text(str(proc.pid))
time.sleep(2)
if proc.poll() is not None:
    raise RuntimeError('Edda exited. Check /content/edda/worker.log')
print('Edda PID',proc.pid)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', help='Existing Colab CLI session name')
    parser.add_argument('server', help='Public wss://.../ws/worker of the controller')
    parser.add_argument('--gpu', choices=('L4','A100','H100'), default='L4',
                        help='Require this GPU in the selected existing runtime')
    parser.add_argument('--controller', required=True, help='SSH host with ~/Edda/data/edda.db')
    parser.add_argument('--key', default=os.environ.get('SSH_KEY', '~/.ssh/id_ed25519_shared'))
    args = parser.parse_args()
    uri = urlsplit(args.server)
    if (uri.scheme != 'wss' or not uri.hostname or uri.path != '/ws/worker' or
            uri.username is not None or uri.query or uri.fragment or args.controller.startswith('-')):
        parser.error('Use the controller WSS endpoint and an SSH host')
    key = os.path.expanduser(args.key)
    colab = os.environ.get('COLAB_BIN', 'colab')
    subprocess.run([colab,'status','-s',args.session],check=True)
    usage = subprocess.check_output([colab,'usage'],text=True)
    balance = re.search(r'Current balance: ([\d.]+)',usage)
    if not balance or float(balance[1]) <= 0:
        raise SystemExit('Cannot confirm positive CU balance')
    name = 'Colab ' + args.gpu
    remote = [colab,'ssh','-s',args.session,'-i',key,'--']
    subprocess.run(remote+['bash','-s','--',MODEL_REV,args.gpu],input=PREPARE.encode(),check=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as bundle:
        for f in FILES:
            bundle.add(ROOT/'worker'/f,arcname=f,recursive=False)
    subprocess.run(remote+['cd /content/edda && tar --no-same-owner -xzf -'],
                   input=buf.getvalue(),check=True)
    read_key = """import sqlite3
db=sqlite3.connect('file:data/edda.db?mode=ro',uri=True)
print(db.execute("select value from settings where key='worker_token'").fetchone()[0])"""
    token = subprocess.check_output(['ssh','-i',key,'-oBatchMode=yes','-oIdentitiesOnly=yes',
        '-oStrictHostKeyChecking=yes','-oClearAllForwardings=yes',args.controller,
        'cd ~/Edda && python3 -B -c '+shlex.quote(read_key)]).strip()
    if not token or b'\n' in token:
        raise SystemExit('Could not read worker credential')
    start = shlex.join(['venv/bin/python','-c',SPAWN,SUPERVISOR,AGENT,args.server,name])
    subprocess.run(remote+['cd /content/edda && '+start],input=token+b'\n',check=True)
    print('Check the inference node in Edda. This Colab session stays allocated.')


if __name__ == '__main__':
    main()
