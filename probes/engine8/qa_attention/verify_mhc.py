"""CPU-only source checks for the two packed mHC cache comparisons."""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from emit import make


HERE = Path(__file__).resolve().parent


def preprocess(src, *defines):
    # Expand our probe's switches without importing toolchain or framework headers.
    src = re.sub(r'^\s*#(?:include\b.*|pragma once)$', '', src, flags=re.M)
    cmd = ['cpp', '-P', '-x', 'c++', *('-D' + d for d in defines), '-']
    out = subprocess.run(cmd, input=src, text=True, stdout=subprocess.PIPE, check=True)
    return ''.join(out.stdout.split())


def check():
    src = (HERE / 'join.asc').read_text()
    src = src.replace('#include "projection.h"', (HERE / 'projection.h').read_text())
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'attn'
        make(path, retire=True)
        for name in ('attention_body.h', 'attention_history.h', 'attention_retire.h'):
            src = src.replace(f'#include "{name}"', (path / name).read_text())

    hint = 'src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);'
    for flags in ((), ('LX_SWA_RETIRE',)):
        base = preprocess(src, *flags)
        variant = preprocess(src, *flags, 'LX_MHC_NO_L2')
        fn = base.index('voidpacked_mhc(')
        load = base.index('DataCopy(dst,src,DataCopyParams{128,24,0,8});', fn)
        assert hint not in base[fn:load]
        assert variant == base[:load] + hint + base[load:]
        if not flags:
            assert 'early=112;' not in base and 'prefetch_history' not in base
            continue
        assert base.count('if(early)read_pages<128>(win,swa,ot,end-rows,early,pages,windowStride,128);') == 1
        assert base.count('early=112;') == 1
        call = 'ifconstexpr(Ratio>0){if(id<6)history_rows=paired_attention::prefetch_history<Ratio,Sparse>(d,id);'
        assert (base.index('qbnext::run(') < base.index(call) < base.index('CrossCoreSetFlag<0,PIPE_FIX>(14);')
                < base.index('paired_attention::calc<Ratio,Sparse>(d,history_rows);'))
        fence = base.index('CrossCoreWaitFlag(10);', base.index('voidprefix_cube('))
        tail = 'read_pages<128>(win[early*16],swa,ot,end-rows+early,rows-early,pages,windowStride,width(rows));'
        assert fence < base.index(tail)
    print('Both joined variants differ only by the packed_mhc hint. SWA issue order checked.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions.')
    check()
