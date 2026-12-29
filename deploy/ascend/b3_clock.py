"""Optional host-side AI Core telemetry. No device numbers or raw SMI output in reports."""
import ctypes
import json
from pathlib import Path
import re
import select
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager

INTERVAL = 0.5
NAME = r'(?:Ascend ?)?910(?:B\w*)?'
PREFIX = r'(\d+) (\d+) '
FORMATS = {
    'chip logic id chip phy-id chip name': r'(\d+) (\d+) ' + NAME,
    'chip name chip logic id chip phy-id': NAME + r' (\d+) (\d+)',
    'chip logic id chip name chip phy-id': r'(\d+) ' + NAME + r' (\d+)',
    'chip logic id chip name': r'(\d+) ' + NAME,
    'chip name chip logic id': NAME + r' (\d+)',
}


def smi(*args):
    return subprocess.check_output(['npu-smi', 'info', *args], text=True, timeout=4)


def physical_ids(text):
    # Some versions omit Phy-ID from -m. Match adjacent inventory rows only.
    column = [' '.join(s.split('|')[1].split()) if '|' in s else '' for s in text.splitlines()]
    if 'Chip Phy-ID' not in column:
        return {}
    result = {}
    for a, b in zip(column, column[1:]):
        card = re.fullmatch(r'(\d+) ' + NAME, a, re.I)
        chip = re.fullmatch(r'(\d+) (\d+)', b)
        if card and chip:
            key = int(card[1]), int(chip[1])
            if key in result:
                raise ValueError('duplicate chip')
            result[key] = int(chip[2])
    return result


def mapping(text, ids):
    """Require unambiguous host Logic ID and Phy-ID agreement for each Docker device."""
    found = []
    pattern = None
    physical = None
    for line in text.splitlines():
        line = ' '.join(line.replace('|', ' ').split())
        if line.lower().startswith('npu id chip id '):
            pattern = FORMATS.get(line.lower()[len('npu id chip id '):].replace('phy id', 'phy-id'))
            continue
        if pattern is None:
            continue
        row = re.fullmatch(PREFIX + pattern, line, re.I)
        if row:
            values = tuple(map(int, row.groups()))
            if len(values) == 3:
                if physical is None:
                    physical = physical_ids(smi())
                values += (physical.get(values[:2]),)
            found.append(values)
    result = []
    for num in map(int, ids):
        matched = [r for r in found if num in r[2:]]
        if len(matched) != 1 or matched[0][2:] != (num, num):
            raise ValueError('ambiguous mapping')
        result.append(matched[0][:2])
    if not result or len(set(result)) != len(ids):
        raise ValueError('duplicate device')
    return result


def sample(lib, device):
    def read(func, kind):
        value = ctypes.c_uint()
        if func(*device, kind, ctypes.byref(value)) != 0:
            raise RuntimeError('DCMI query failed')
        return value.value
    try:
        # dcmi_interface_api.h: current/max AI Core clock, NPU utilization.
        cur = read(lib.dcmi_get_device_frequency, 7)
        peak = read(lib.dcmi_get_device_frequency, 9)
        util = read(lib.dcmi_get_device_utilization_rate, 13)
        if 0 < cur <= peak < 10000 and util <= 100:
            return cur, peak, util
    except RuntimeError:
        pass
    return None


def histogram(data):
    valid = [r for r in data if r is not None]
    return dict(status='ok' if valid else 'unknown', samples=len(valid), unknown=len(data)-len(valid),
                max_mhz=sorted({p for _, p, _ in valid}),
                current_mhz=Counter(c for c, _, _ in valid),
                busy_mhz=Counter(c for c, _, u in valid if u >= 90),
                idle_mhz=Counter(c for c, _, u in valid if u == 0))


def report(series, count):
    ranks = []
    for i in range(count):
        overall = histogram([s[i] for _, s in series])
        # Last count is observed after the next sample. Exclude startup, audits,
        # the first completed request, and shutdown after the final timed row.
        final = series[-1][0] if series else 0
        measured = histogram([s[i] for n, s in series if 0 < n < final])
        ranks.append(dict(rank=i, including_startup=overall, prepare_window=measured))
    return dict(status='ok' if all(r['including_startup']['samples'] for r in ranks) else 'unknown',
                source='DCMI', mapping='npu-smi info -m, unique logic=phy',
                order='requested device order', busy_npu_pct=90, idle_npu_pct=0,
                interval_s=INTERVAL, prepare_window='between completed timed rows, approximate',
                ranks=ranks)


def monitor(folder, ids):
    devices = mapping(smi('-m'), ids)
    lib = ctypes.CDLL('/usr/local/dcmi/libdcmi.so')
    if lib.dcmi_init() != 0:
        raise RuntimeError('DCMI unavailable')
    path = folder / 'bench' / 'fast-qb-wo-overlap-ep' / 'prepare.jsonl'
    series = []
    count = offset = 0
    while True:
        if path.is_file() and path.stat().st_size > offset:
            with path.open('rb') as f:
                f.seek(offset)
                for line in f:
                    if not line.endswith(b'\n'):
                        break
                    offset += len(line)
                    if 'step_ms' in json.loads(line):
                        count += 1
        series.append((count, [sample(lib, d) for d in devices]))
        if select.select([sys.stdin], [], [], INTERVAL)[0]:
            break
    return report(series, len(ids))


@contextmanager
def observe(ids, folder):
    """Keep DCMI and driver failures in a separate process outside the timing path."""
    proc = None
    data = dict(status='unknown', ranks=[])
    try:
        proc = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), str(folder), *ids],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True)
    except OSError:
        pass
    try:
        yield
    finally:
        if proc is not None:
            try:
                stdout, _ = proc.communicate(timeout=3)
                if proc.returncode == 0:
                    obj = json.loads(stdout.splitlines()[-1])
                    if isinstance(obj, dict) and obj.get('source') == 'DCMI':
                        data = obj
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            except (OSError, ValueError, IndexError):
                pass
        if data.get('status') != 'ok':
            print('Warning: clock mapping or measurement unavailable', file=sys.stderr)
        try:
            (Path(folder) / 'clock.json').write_text(json.dumps(data, indent=2)+'\n')
        except OSError:
            print('Warning: unable to save clock summary', file=sys.stderr)


if __name__ == '__main__':
    print(json.dumps(monitor(Path(sys.argv[1]), sys.argv[2:])))
