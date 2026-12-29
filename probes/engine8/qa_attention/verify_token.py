"""Check the T6 token handoff, shared cache policy, UB layout and RoPE addresses on CPU."""
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from emit import make
from verify_mhc import preprocess

HERE = Path(__file__).resolve().parent


def ordered(text, *items):
    start = 0
    for item in items:
        start = text.index(item, start) + len(item)


def check_layout(body):
    # UB offsets are in bytes. The query scale is used in prefetch_token
    # before the overlapping yf buffer is written in finish_token.
    assert 'TOKEN_N=4096;' in body
    scale = (32768 + 24 * 4, 32768 + 32 * 4)
    assert 'local_scale=ub<float>(32768+24*sizeof(float),8);' in body
    assert 'Brcb(sf[64],local_scale,1,{1,8});' in body
    assert 'BinaryRepeatParams{1,1,0,8,8,0}' in body
    spans = {}
    for key, dtype, offset, count in re.findall(r'auto(\w+)=ub<(\w+)>\((\d+),(\d+|8\*64|TOKEN_N)\);', body):
        lo = int(offset)
        n = int({'TOKEN_N': 4096, '8*64': 512}.get(count, count))
        hi = lo + n * (2 if dtype == 'B' else 4)
        assert lo % 32 == 0 and hi <= 192 * 1024
        if key != 'yf':
            assert hi <= scale[0] or lo >= scale[1]
        assert spans.setdefault(key, (lo, hi)) == (lo, hi)
    assert set(spans) == set('wb sf pair sign c s sc xv other xr yf yb'.split())
    by_start = sorted(spans.values())
    assert all(prev[1] <= cur[0] for prev, cur in zip(by_start, by_start[1:]))
    assert 'Cast(xv,yb[448],RoundMode::CAST_NONE,64,8,UnaryRepeatParams{1,1,8,32});' in body
    assert 'Cast(yb[448],xv,RoundMode::CAST_RINT,64,8,UnaryRepeatParams{1,1,32,8});' in body
    old = [half * 2048 + h * 512 + 448 + i for half in range(2) for h in range(4) for i in range(64)]
    new = [h * 512 + 448 + i for h in range(8) for i in range(64)]
    assert old == new and max(new) == 4095


def check():
    src = (HERE / 'join.asc').read_text()
    for header in ('projection.h', 'token.h'):
        src = src.replace(f'#include "{header}"', (HERE / header).read_text())
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / 'attn'
        make(out, retire=True)
        src = src.replace('#include "attention_retire.h"', (out / 'attention_retire.h').read_text())
    old = preprocess(src, 'LX_SWA_RETIRE')
    new = preprocess(src, 'LX_SWA_RETIRE', 'LX_QB_TOKEN')
    assert old.split('namespaceqbfused')[0] == new.split('namespaceqbfused')[0]
    assert old.split('structAttentionDesc')[1].split('voidprojection_attention')[0] == (
        new.split('structAttentionDesc')[1].split('voidprojection_attention')[0])
    assert old.split('extern"C"voidlaunch_projection')[1] == new.split('extern"C"voidlaunch_projection')[1]
    assert 'SetL2CacheHint' not in new.split('voidpacked_mhc(')[1].split('DataCopy(dst,src')[0]
    assert 'prefetch_token(' not in old and 'prefetch_half(' not in new
    assert 's=ub<float>(32768,256);' in new.split('voidquantize(')[1]
    assert 'Muls(s[24],s[64],1.f/127.f,8);' in new
    check_layout(new.split('namespaceqbfused{')[1].split('structAttentionDesc')[0])
    k = new.split('voidprojection_attention(')[1].split('extern"C"')[0]
    assert 'KERNEL_TYPE_MIX_AIC_1_1' in k and '<<<20,nullptr,stream>>>' in new
    assert 'constintrole=id<n?id+n:(id<2*n?id-n:id);' in k
    roles = [i + 6 if i < 6 else i - 6 if i < 12 else i for i in range(20)]
    assert sorted(roles) == list(range(20))
    assert [i for i, role in enumerate(roles) if 6 <= role < 12] == list(range(6))
    assert [i for i, role in enumerate(roles) if role < 6] == list(range(6, 12))
    # The Cube-wide QA fence remains. The extra per-pair 11 is gone.
    assert k.count('CrossCoreWaitFlag(11);') == 1 and 'CrossCoreSetFlag<2,PIPE_MTE3>(11);' not in k
    ordered(k, 'CrossCoreSetFlag<0,PIPE_FIX>(11);', 'CrossCoreWaitFlag(11);',
            'CrossCoreSetFlag<2,PIPE_FIX>(8);', 'CrossCoreWaitFlag(12);', 'CrossCoreWaitFlag(13);',
            'qbnext::run(', 'paired_attention::prefetch_history', 'if(id>=n&&id<2*n)CrossCoreWaitFlag(9);',
            'CrossCoreSetFlag<0,PIPE_FIX>(14);', 'CrossCoreWaitFlag(14);', 'CrossCoreSetFlag<2,PIPE_FIX>(15);')
    assert k.count('CrossCoreSetFlag<0,PIPE_MTE3>(5);') == 1
    ordered(k, 'if(!query)CrossCoreWaitFlag(8);', 'qa6raw::quantize(qr,qi,qs,t,4);',
            'CrossCoreSetFlag<2,PIPE_MTE3>(12);', 'PipeBarrier<PIPE_ALL>();', 'qbfused::prefetch_token(f,t);',
            'CrossCoreWaitFlag(15);', 'qbfused::finish_token(', 'elseif(role<n){', 'qa6raw::rotate<int32_t>',
            'qa6raw::rotate<int64_t>', 'CrossCoreSetFlag<2,PIPE_MTE3>(9);', 'CrossCoreWaitFlag(15);',
            'if(id<6)CrossCoreSetFlag<2,PIPE_MTE3>(10);', 'paired_attention::calc<Ratio,Sparse>(d,history_rows);')
    print('T6 token handoff, default packed mHC cache, UB ranges and 512 RoPE indices checked.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions.')
    check()
