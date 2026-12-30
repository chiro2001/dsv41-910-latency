"""Stage an isolated W1-only 24-Cube variant of the T6 bitmap operator."""
import argparse
from pathlib import Path
import shutil

from generate import BITMAP, once

FILES = ('build.sh', 'compile.sh', 'act.asc', 'top.asc', 'up.asc', 'bitmap910.py', 'rfhost.cpp')


def stage(destination):
    dst = destination.resolve()
    if dst.exists():
        raise FileExistsError('Use a fresh staging directory')
    edits = {
        'rfhost.cpp': [('grid==18', 'grid==24')],
        'bitmap910.py': [('8, 18, 0', '8, 24, 0'),
                         ('dict(mode=mode, layers=', 'dict(w1_grid=24, mode=mode, layers=')],
        'up.asc': [('if constexpr(W==256)', 'if constexpr(W==192)'),
                   ('4608,256,1024,256,209>', '4608,192,1280,256,209>')],
    }
    sources = {}
    for name, changes in edits.items():
        s = (BITMAP/name).read_text()
        for old, new in changes:
            s = once(s, old, new)
        sources[name] = s
    dst.mkdir(parents=True)
    for name in FILES:
        if name in sources:
            (dst/name).write_text(sources[name])
        else:
            shutil.copy2(BITMAP/name, dst/name)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path)
    stage(p.parse_args().destination)
