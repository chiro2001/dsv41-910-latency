"""Device-free startup probe. Run via stdin inside the existing benchmark image."""
import importlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import time


def counters(path, fields):
    try:
        rows = Path(path).read_text().splitlines()
    except OSError:
        return {}
    out = {}
    for line in rows:
        parts = line.replace(':', ' ').split()
        if len(parts)==2 and parts[0] in fields and parts[1].isdigit():
            out[parts[0]] = int(parts[1])
    return out


def sample():
    r = resource.getrusage(resource.RUSAGE_SELF)
    io = counters('/proc/self/io', ('read_bytes','rchar'))
    throttle = counters('/sys/fs/cgroup/cpu.stat', ('nr_throttled','throttled_usec'))
    if not throttle:
        throttle = counters('/sys/fs/cgroup/cpu/cpu.stat', ('nr_throttled','throttled_time'))
    return dict(wall_s=time.perf_counter(), cpu_s=time.process_time(),
                system_s=r.ru_stime, major=r.ru_majflt, minor=r.ru_minflt,
                voluntary=r.ru_nvcsw, involuntary=r.ru_nivcsw, **io, **throttle)


def measure(label, fn):
    start = sample()
    try:
        result = fn()
    except Exception as exc:
        print(json.dumps(dict(phase=label, error=type(exc).__name__)), flush=True)
        raise SystemExit(2) from None
    diff = {k:round(v-start[k],4) for k,v in sample().items() if k in start}
    print(json.dumps(dict(phase=label, **diff)), flush=True)
    return result


def files():
    paths = []
    for package in ('torch', 'vllm', 'vllm_ascend', 'transformers'):
        base = Path(importlib.util.find_spec(package).origin).parent
        for p in sorted(base.glob('*/*.py'))[:128]:
            if p.is_file() and not p.is_symlink():
                paths.append(p)
    return paths


def read(paths):
    count = 0
    for path in paths:
        with path.open('rb') as f:
            count += len(f.read(65536))
    return count


def main():
    if any(Path('/dev').glob('davinci*')):
        raise SystemExit('Run without device mounts')
    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    print(json.dumps(dict(affinity=len(os.sched_getaffinity(0)))), flush=True)
    measure('python', lambda:sum((i*17)%257 for i in range(4000000)))
    paths = measure('list', files)
    a = measure('read1', lambda:read(paths))
    b = measure('read2', lambda:read(paths))
    if not paths or a != b:
        raise SystemExit('File set changed or empty')
    print(json.dumps(dict(files=len(paths), bytes=a)), flush=True)
    for module in ('torch', 'transformers', 'vllm'):
        measure(module, lambda:importlib.import_module(module))


if __name__ == '__main__':
    main()
