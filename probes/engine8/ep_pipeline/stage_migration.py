"""Stage two worker overlays for a private eight-rank experiment."""
from pathlib import Path
import argparse
import numpy as np
from layout import calibrate
from generate import once


def patch_peer(text):
    allocate = """            buf=c.c_void_p()
            acl('aclrtMalloc'"""
    text = once(text, allocate,
                "            size=c.c_size_t((14 if i==(r^1) else 2)*1024*1024)\n"+allocate)
    text = once(text, '                assert topo.value & (32|64)', '''                if i==(r^1): assert topo.value & 32
                assert topo.value & (32|64)''')
    return once(text, '    table,finish=remote_setup()', '''    table,finish=remote_setup()
    trace910._ep_return=(table,int(table.cpu()[8+(r^1)])+2*1024*1024,acl)''')


def patch_trace(text):
    return once(text, "                importlib.import_module('fast8').install()", """                importlib.import_module('fast8').install()
                import sys
                probe=os.environ['EP_MIGRATION_DIR']
                if os.environ["EP_MIGRATION_CHECK"] not in ("0","1"):
                    raise ValueError("EP_MIGRATION_CHECK must be 0 or 1")
                sys.path.insert(0,probe)
                importlib.import_module('migration_hook').install(probe,os.environ['EP_MIGRATION_CHECK']=='1')""")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calibration', type=Path, nargs='+', required=True)
    p.add_argument('--peer', type=Path, required=True)
    p.add_argument('--trace', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    hot = calibrate(np.concatenate([np.load(f, allow_pickle=False) for f in a.calibration]))
    a.out.mkdir(parents=True, exist_ok=False)
    np.save(a.out/'replicas.npy', hot[:, :, :3].astype(np.int32), allow_pickle=False)
    for name, fn, src in [('peer.py', patch_peer, a.peer), ('trace910.py', patch_trace, a.trace)]:
        text = fn(src.read_text())
        compile(text, name, 'exec')
        (a.out/name).write_text(text)
    (a.out/'migration_hook.py').write_text(Path(__file__).with_name('migration_hook.py').read_text())
