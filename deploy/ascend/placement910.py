"""Optional rank-local CPU placement and read-only host allocation observations."""
import os
from contextlib import contextmanager
from pathlib import Path
import re

from weights import require


def node_plan(value, world):
    if value is None:
        return [None]*world
    fields=value.split(',')
    require(len(fields)==world and all(re.fullmatch('0|[1-9][0-9]{0,4}',f) for f in fields),
            'Use one CPU node per logical rank, e.g. --host-nodes 0,1 for two ranks')
    return list(map(int,fields))


def node_cpus(node, root=Path('/sys/devices/system/node')):
    cpus=set()
    for field in (root/f'node{node}'/'cpulist').read_text().strip().split(','):
        if not field:
            continue
        lo,_,hi=field.partition('-')
        cpus.update(range(int(lo),int(hi or lo)+1))
    cpus.intersection_update(os.sched_getaffinity(0))
    require(cpus,'No allowed CPUs for requested node')
    return cpus


@contextmanager
def temporary_cpus(cpus):
    """cpus was validated against this worker's inherited cpuset before binding."""
    original=os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0,cpus)
        require(os.sched_getaffinity(0)==cpus,'Requested CPU set is no longer available')
        yield
    finally:
        os.sched_setaffinity(0,original)
        require(os.sched_getaffinity(0)==original,'Affinity restore failed')


def bind_worker(node, root=Path('/sys/devices/system/node')):
    """Call before torch import. Never widen a worker's inherited cpuset."""
    if node is None:
        return
    cpus=node_cpus(node,root)
    os.sched_setaffinity(0,cpus)
    require(os.sched_getaffinity(0)==cpus,'CPU affinity did not take effect')


def mapping_info(addr, size, maps, numa):
    """numa_maps counts pages for a whole VMA. Never assign a shared VMA to a tensor."""
    for line in maps:
        first,last=line.split(maxsplit=1)[0].split('-')
        lo,hi=int(first,16),int(last,16)
        if lo<=addr and addr+size<=hi:
            fields=numa.get(lo,[])
            pages={s[1:s.index('=')]:int(s.split('=')[1])
                   for s in fields if re.fullmatch('N[0-9]+=[0-9]+',s)}
            if pages:
                return dict(scope='exact' if hi-lo==size else 'containing',
                            vma_bytes=hi-lo,pages=pages)
            break
    return dict(scope='unknown')


def observe(buffers, proc=Path('/proc/self')):
    """Report metadata only. Several drivers hide page counts for DMA mappings."""
    try:
        maps=(proc/'maps').read_text(errors='replace').splitlines()
        lines=(proc/'numa_maps').read_text(errors='replace').splitlines()
        numa={int(f[0],16):f[1:] for f in map(str.split,lines) if f}
    except (OSError,ValueError):
        maps,numa=[],{}
    result={}
    for label,tensor,block in buffers:
        size=tensor.numel()*tensor.element_size()
        item=mapping_info(tensor.data_ptr(),size,maps,numa)
        item['bytes']=size
        try:
            item['pinned']=bool(tensor.is_pinned())
        except (RuntimeError,NotImplementedError,TypeError,AttributeError):
            item['pinned']=None
        if block is not None:
            registered=getattr(block,'_registered',None)
            item['registered']=registered if isinstance(registered,bool) else None
            item['device_table']=getattr(block,'ptrs',None) is not None
        result[label]=item
    return result


def engram_plan(value):
    """Eight entries in logical rank order. 'x' leaves the inherited affinity alone."""
    if value is None:
        return None
    parts=value.split(',')
    require(len(parts)==8 and any(v!='x' for v in parts),'Expected eight ranks and at least one node')
    return [None if v=='x' else node_plan(v,1)[0] for v in parts]


def instrument_allocations(cls, plan, get_rank):
    """Scope affinity to the existing HostUvaBuffer constructor, never to inference."""
    from functools import wraps
    original=cls._allocate_host_table
    require(not getattr(original,'_lx_placed',False),'Duplicate Engram allocation hook')
    counts={'_codes_uva':0,'_scales_uva':0}
    stats=dict(counts=counts)

    @wraps(original)
    def allocate(self,shape,dtype,device,name):
        rank=get_rank()
        require(0<=rank<8 and rank==stats.setdefault('rank',rank),'Expected one rank per worker')
        node=plan[rank]
        stats['node']=node
        require(name in counts and self._shared_group is None,'Expected rank-local Engram tables')
        if node is None:
            buf=original(self,shape,dtype,device,name)
        else:
            with temporary_cpus(node_cpus(node)):
                buf=original(self,shape,dtype,device,name)
        counts[name]+=1
        return buf

    allocate._lx_placed=True
    cls._allocate_host_table=allocate
    return stats


def install():
    import torch.distributed as dist
    from vllm_ascend.models.deepseek_v41.engram.embedding import AscendParallelEngramEmbedding
    global allocation_stats
    def rank():
        require(dist.is_initialized() and dist.get_world_size()==8,'Need eight distributed workers')
        return dist.get_rank()
    plan=engram_plan(os.environ['LX_ENGRAM_NODES'])
    allocation_stats=instrument_allocations(AscendParallelEngramEmbedding,plan,rank)


def check_allocations(item, plan):
    actual=item.get('engram_placement')
    if plan is None:
        require(actual is None,'Unexpected Engram allocation hook')
        return
    rank=item['rank']
    require(actual==dict(rank=rank,node=plan[rank],counts={'_codes_uva':2,'_scales_uva':2}),
            f'Expected two Engram code and scale pairs on rank {rank}')
    tables=item['target'].get('engram_buffers',[])
    require(len(tables)==2 and all(isinstance(t.get(k),dict) and
            t[k].get('registered') is True and t[k].get('device_table') is True
            for t in tables for k in ('codes','scales')), f'Unverified Engram tables on rank {rank}')
