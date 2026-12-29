"""CPU checks for token-only early KV issue, L1/L0B ranges and QK panel ordering."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from emit import make
from verify_mhc import preprocess
from verify_token import ordered

HERE = Path(__file__).resolve().parent
TOKEN = ('LX_SWA_RETIRE', 'LX_QB_TOKEN')
EARLY = (*TOKEN, 'LX_EARLY_KV')


def check_guards(header):
    # Invalid macro combinations must fail even if this header is included directly.
    invalid = (TOKEN, ('LX_EARLY_KV',), ('LX_EARLY_KV', 'LX_QB_TOKEN'),
               ('LX_EARLY_KV', 'LX_SWA_RETIRE'), (*EARLY, 'LX_MHC_NO_L2'), (*EARLY, 'LX_SWA_HISTORY'))
    for flags in invalid:
        cmd = ['cpp', '-P', '-x', 'c++', *('-D' + f for f in flags), '-']
        result = subprocess.run(cmd, text=True, input=header, capture_output=True)
        assert result.returncode != 0 and 'Early KV requires token handoff' in result.stderr


def check_source():
    src = (HERE / 'join.asc').read_text()
    with TemporaryDirectory() as tmp:
        base, candidate = Path(tmp) / 'base', Path(tmp) / 'candidate'
        make(base, retire=True)
        make(candidate, early_kv=True)
        assert not (base / 'attention_early_kv.h').exists()
        for old in base.iterdir():
            assert old.read_bytes() == (candidate / old.name).read_bytes()
        check_guards((candidate / 'attention_early_kv.h').read_text())
        for name in ('attention_retire.h', 'attention_early_kv.h'):
            src = src.replace(f'#include "{name}"', (candidate / name).read_text())
    src = src.replace('#include "token.h"', (HERE / 'token.h').read_text())
    token, early = preprocess(src, *TOKEN), preprocess(src, *EARLY)
    # Keep projection, token ownership, history prefetch, matrix reductions and PV unchanged.
    left = 'elseld(part,tile[k*n],n*D);'
    warm = 'elseif(!Warm||k>=2*D)ld(part,tile[k*n],n*D);'
    assert token.count(left) == early.count(warm) == 1
    t = token.split('intspan=count>352?160:H;')
    e = early.split('intspan=count>352?160:H;')
    assert len(t) == len(e) == 2 and t[0].replace(left, warm) == e[0]
    end = 'fence<HardEvent::M_FIX>(0);'
    assert t[1].split(end, 1)[1] == e[1].split(end, 1)[1]
    tail = 'read_pages<128>(win[early*16],swa,ot,end-rows+early,rows-early,pages,windowStride,width(rows));'
    wait = 'CrossCoreWaitFlag(10);'
    query = 'read(q,gm<B>(query)[t*Heads*H],Heads,H,M);'
    ordered(t[1], wait, query, tail)
    block = e[1].split(end, 1)[0]
    ordered(block, tail, 'SetFlag<HardEvent::MTE2_MTE1>(0);',
            'if(count)read_cmp<Ratio,Sparse>(cm,cmp,ct,count,0,span,stride,cpages);',
            'WaitFlag<HardEvent::MTE2_MTE1>(0);', 'constinttile0=width(rows)*(Ratio==1?64:128);',
            'ld(b,win,tile0);', 'ld(b[16384],win[tile0],tile0);', wait, query,
            'SetFlag<HardEvent::MTE2_MTE1>(2);', 'if(count){SetFlag<HardEvent::MTE2_MTE1>(1);',
            'if(span<H){read_cmp<Ratio,Sparse>(cm[160*width(count)],cmp,ct,count,160,192,stride,cpages);',
            'SetFlag<HardEvent::MTE2_MTE1>(3);', 'WaitFlag<HardEvent::MTE2_MTE1>(2);',
            'ld(a,q,M*H);', 'gemm_tile<false,(Ratio==1?64:128),true>(a,b,c,win,0,H,rows);')
    assert block.count(wait) == block.count(tail) == block.count(query) == 1
    assert block.count('read_cmp<') == 2
    assert early.count('gemm_tile<false,(Ratio==1?64:128),true>') == 1
    kernel = early.split('voidprojection_attention(')[1].split('extern"C"')[0]
    ordered(kernel, 'paired_attention::prefetch_history', 'if(id>=n&&id<2*n)CrossCoreWaitFlag(9);',
            'CrossCoreSetFlag<0,PIPE_FIX>(14);', 'CrossCoreWaitFlag(14);', 'CrossCoreSetFlag<2,PIPE_FIX>(15);')
    ordered(kernel, 'qa6raw::rotate<int64_t>', 'CrossCoreSetFlag<2,PIPE_MTE3>(9);', 'CrossCoreWaitFlag(15);',
            'PipeBarrier<PIPE_ALL>();', 'paired_attention::calc<Ratio,Sparse>(d,history_rows);')


def check_panels():
    for step in (64, 128):
        for rows in range(1, 129):
            n = (rows + 31) & ~31
            # (source, L0B offset, length) in BF16 elements.
            width = n * step
            baseline = [(k * n, 16384 * ((k // step) % 2), width) for k in range(0, 512, step)]
            first = [(0, 0, width), (width, 16384, width)]
            remaining = [(k * n, 16384 * ((k // step) % 2), width) for k in range(2 * step, 512, step)]
            assert first + remaining == baseline
            assert all(src + length <= 128 * 512 and dst + length <= 32768 for src, dst, length in first)
            assert width % 256 == 0 and width <= 16384
            assert 32768 + 2 * n * 512 <= 163840
    for count in range(513):
        n = (count + 31) & ~31
        channels = 160 + 192 if count > 352 else 512
        assert 163840 + 2 * n * channels <= 512 * 1024


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions.')
    check_source()
    check_panels()
    print('Early KV guards, issue order, 256 SWA panel layouts and 513 compressed lengths checked.')
