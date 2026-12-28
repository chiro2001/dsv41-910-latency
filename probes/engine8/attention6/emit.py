"""Build two standalone prefix variants, reusing the existing SWA and torch binding."""
from pathlib import Path
import sys


def change(src, before, after, expected=1):
    if src.count(before)!=expected:
        raise ValueError('Inspect the base source before changing '+before)
    return src.replace(before,after)


def emit(dest, lanes):
    if lanes not in (1,2):
        raise ValueError('Use one or two Vector workers per Cube')
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    base = (root/'probes/w4a8/shortkv.asc').read_text()
    end = 'DataCopy(gm<B>(out)[(t*Heads+lane*R)*H],f,R*H);'
    base = change(base,end,end+'\n    ResetMask();')
    if lanes==1:
        base = change(base,'constexpr int R=Heads/2;', 'constexpr int R=Heads;')
        # Eight heads, up to 512 rows, two segments. Byte offsets in UB.
        # x 2..34 KiB, bp 34..50, ab 50..82, f 82..90, tmp 90..154.
        offsets = {18432:34816,26624:51200,43008:83968,49152:92160,
                   122880:163840,123136:164096,123392:164352,123648:164608,
                   123904:164864,124928:166912}
        for old,new in offsets.items():
            base=change(base,'>('+str(old)+',','>('+str(new)+',')
        base=change(base,'''DataCopyPad(high,gm<float>(sink)[lane*R],DataCopyExtParams{1,R*4,0,0,0},
                    DataCopyPadExtParams<float>{true,0,4,0});''','DataCopy(high,gm<float>(sink),8);')
    else:
        base='#define LX_TWO_VECTOR\n'+base
    prefix=f'attn6v{lanes}_'
    binding=(root/'qkv/paged_binding.cpp').read_text()
    for call in ('lx_prefix','lx_sparse'):
        binding=change(binding,call+'(',prefix+call+'(',2)
    binding=change(binding,'lxr_paged',f'attn6v{lanes}',4)
    dest.mkdir()
    (dest/'shortkv.asc').write_text(base)
    (dest/'binding.cpp').write_text(binding)
    for name in ('paged_prefix.h','prefix_gather.h'):
        (dest/name).write_text((here/name).read_text().replace('attn6_',prefix))


if __name__=='__main__':
    for n in (1,2):
        emit(Path(sys.argv[1])/str(n),n)
