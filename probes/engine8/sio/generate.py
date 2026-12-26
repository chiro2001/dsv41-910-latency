"""Derive the two SIO kernels from the same projection code as the reference."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def replace(text, key, value):
    if text.count(key) != 1:
        raise ValueError(f'Expected exactly one match for {key!r}')
    return text.replace(key, value)


def stages(src):
    start = src.index('    DataCopyPad(coeff,')
    coeff = src[start:src.index('    DataCopy(raw,', start)]
    end = src.index('    #pragma unroll', start)
    if src[start:end].count('DataCopy(raw[D],gm<B>(R)[ro],rows);') != 1:
        raise ValueError('mHC residual load changed')
    return '#include "transfer.h"\n' + src[:start] + """
    static_assert(!NORMALIZE && D==1024);
    auto count=gm<int>(inbox+73728+128*idx);
    auto ready=gm<int>(inbox+65536+128*idx);
    auto signal=gm<int>(peer+65536+128*idx);
    auto tick=ub<int>(96*1024,8);
    DataCopy(raw,gm<B>(X)[xo],D);
    invalidate(count);
    int phase=count.GetValue(0)+1;
    if(phase<=0) return;
    Duplicate(tick,phase,8);
    fence<HardEvent::V_MTE3>();
    fence<HardEvent::MTE2_MTE3>();
    DataCopy(gm<B>(peer)[xo],raw,D);
    PipeBarrier<PIPE_MTE3>();
    DataCopy(signal,tick,8);
    DataCopy(count,tick,8);
    // Load the residual and the local coefficients while the peer pushes.
""" + coeff + """
    DataCopy(raw[D],gm<B>(R)[ro],rows);
    fence<HardEvent::MTE2_V>();
    Brcb(scale,coeff,4,{1,8});
    Cast(xf,raw,RoundMode::CAST_NONE,5*D);
    fence<HardEvent::MTE3_S>();
    if(!wait_for(ready,phase)) {
        // Preserve the failure across graph replays. The host rejects the run.
        count.SetValue(0,-1);
        invalidate(count);
        return;
    }
    fence<HardEvent::S_MTE2>();
    DataCopy(raw[5*D],gm<B>(inbox)[xo],D);
    fence<HardEvent::MTE2_V>();
    Cast(xf[5*D],raw[5*D],RoundMode::CAST_NONE,D);
    vbar();
    Add(xf,xf,xf[5*D],D);
    // Match the BF16 rounding at the original two-rank HCCL output.
    vbar();
    Cast(raw,xf,RoundMode::CAST_RINT,D);
    vbar();
    Cast(xf,raw,RoundMode::CAST_NONE,D);
    vbar();
""" + src[end:]


def generate():
    dest = HERE/'build'
    dest.mkdir(exist_ok=True)
    base = ROOT/'probes/w4a8'
    helper = (ROOT/'mhc/exact/build/stages.h').read_text()
    helper = replace(helper, 'int block=GetBlockIdx()', 'int block, GM_ADDR inbox, GM_ADDR peer')
    (dest/'stages.h').write_text(stages(helper))

    gate = (base/'gate.asc').read_text().replace('lxr_ffn_gate', 'lxr_ffn_exchange')
    gate = replace(gate, 'launch_gate', 'launch_exchange')
    gate = replace(gate, 'GM_ADDR logits,int n,int width)',
                   'GM_ADDR logits,GM_ADDR inbox,GM_ADDR peer,int n,int width)')
    gate = replace(gate, 'NE,id);', 'NE,id,inbox,peer);')
    gate = replace(gate, 'a[16],n,width);', 'a[16],a[17],a[18],n,width);')
    (dest/'gate.asc').write_text(gate)

    qa = (base/'roll_piece.asc').read_text().replace('lx_roll_piece', 'lx_ipc_roll')
    qa = replace(qa, 'void roll_piece(', 'void roll_exchange(')
    qa = replace(qa, 'ARGS,int n,int mode)', 'ARGS,GM_ADDR inbox,GM_ADDR peer,int n,int mode)')
    qa = replace(qa, 'NE,ix);', 'NE,ix,inbox,peer);')
    qa = replace(qa, 'a[20],n,mode);', 'a[20],a[21],a[22],n,mode);')
    (dest/'qa.asc').write_text(qa)


if __name__ == '__main__':
    generate()
