"""Run the weight-free T6 metadata probe in a single-device 0.35 container."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

from host import ROOT, choose_base, runtime_flags


def stage(dest):
    for name in ('runner/meta910.py', 'runner/slot910.py', 'env/base.sh',
                 'deploy/ascend/slot_replay.py'):
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)


def command(a, temp, name):
    base = choose_base(a.soc, a.base_image, '0.35')
    script = """
set -eo pipefail
d=$(mktemp -d)
cp -R /source/. "$d"
cd "$d"
if [[ -z "$ASCEND_HOME_PATH" ]]; then
    for f in /usr/local/Ascend/{ascend-toolkit,nnal/atb,cann}/set_env.sh; do
        if [[ -f $f ]]; then source "$f"; fi
    done
fi
source env/base.sh
export PYTHONDONTWRITEBYTECODE=1
for queue in "$@"; do
    TASK_QUEUE_ENABLE="$queue" python3 -Bu deploy/ascend/slot_replay.py --samples "$SAMPLES" --batch "$BATCH"
done
"""
    return [a.docker, 'run', '--rm', '--pull=never', '--network=none', '--init',
            '--name', name, '--ulimit', 'memlock=-1:-1', *runtime_flags(a, [str(a.device)]),
            '-v', str(temp)+':/source:ro', '-e', f'SAMPLES={a.samples}', '-e', f'BATCH={a.batch}',
            '--entrypoint', 'bash', base, '-c', script, 'slot-probe',
            *(['1','0'] if a.queue == 'both' else [a.queue])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--soc', choices=('a2','a3'), required=True)
    p.add_argument('--device', type=int, required=True)
    p.add_argument('--queue', choices=('1','0','both'), default='both')
    p.add_argument('--samples', type=int, choices=(16,32,64,128), default=64)
    p.add_argument('--batch', type=int, choices=(1,8,32), default=1)
    p.add_argument('--base-image')
    p.add_argument('--runtime', choices=('auto','ascend','manual'), default='auto')
    p.add_argument('--docker', default='docker')
    a = p.parse_args()
    if a.device < 0:
        p.error('negative device ID')
    name = 'dsv41-slot-' + uuid.uuid4().hex[:12]
    with tempfile.TemporaryDirectory(prefix='dsv41-slot-') as temp:
        stage(Path(temp))
        cmd = command(a, temp, name)
        try:
            subprocess.run(cmd, check=True, timeout=900)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            subprocess.run([a.docker, 'stop', '--time', '20', name], check=False, timeout=60)
            raise


if __name__ == '__main__':
    main()
