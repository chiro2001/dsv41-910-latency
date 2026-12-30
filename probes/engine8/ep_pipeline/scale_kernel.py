"""Generate the physical subgroup transport for dummy T6/T5 ladder probes only.

The harness gives the kernels a table of eight outbound and eight inbound
slots, padded with nulls for unused peers. The all-gather logical output
remains eight shards wide. Missing rows are copies, never new participants.
"""
import argparse
from pathlib import Path
from generate import once
from ladder import source

ENGINE=Path(__file__).resolve().parent.parent


def gather(world):
    wire=(ENGINE/'fast8/gather/wire.asc').read_text()
    a=wire.index('    int order=block')
    b=wire.index('    PipeBarrier<PIPE_ALL>();',a)

    def copies(buf,owner):
        return (f'    for(int v=0;v<{8//world};v++)'
                f'DataCopy(gm<int8_t>(y)[((row*8+{owner}+{world}*v)*units+begin)*32],{buf},len);')

    if world==1:
        body=copies('data','rank')+'\n'
    elif world in (2,4):
        body=wire[a:b].replace('d<7',f'd<{world-1}').replace('%7',f'%{world-1}')
        body=body.replace('rank+7',f'rank+{world-1}').replace(')&7',f')&{world-1}')
        for owner,buf in [('rank','data'),('peer','data[(d+1)*SLOT]')]:
            line=f'    DataCopy(gm<int8_t>(y)[((row*8+{owner})*units+begin)*32],{buf},len);'
            body=once(body,line,copies(buf,owner))
    else:
        raise ValueError('Use the original eight-way wire for a full engine')
    return wire[:a]+body+wire[b:]


def kernels(world):
    wire=gather(world)
    hop=(ENGINE/'direct_sum/hop.asc').read_text()
    base=(ENGINE/'fast8/reduce/merge.asc').read_text()
    block=source(world)
    merge=block[block.index('namespace ladder2 {'):block.index('extern "C" void column_run')]
    tail=base[base.index('extern "C" void all_ep'):].replace('epjoin::','ladder2::')
    # This ABI reports the *limit*; there are only world-1 physical peers.
    tail=once(tail,'return merged ? 4 : 7;', 'return 7;')
    left=hop.index('    int order=kind')
    end=hop.index('\n}\n}',left)
    if world==1:
        reduce='    PipeBarrier<PIPE_ALL>();'
    else:
        start=merge.index('    constexpr int P=')
        reduce=merge[start:merge.index('\n}\n}',start)].replace('block*D','off')
    return {'hop.asc':hop[:left]+reduce+hop[end:],
            'merge.asc':'#include "hop.asc"\n'+merge+tail,
            'wire.asc':wire}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    for n in (1,2,4):
        d=args.out/str(n)
        d.mkdir(parents=True,exist_ok=False)
        for name,code in kernels(n).items():
            (d/name).write_text(code)
