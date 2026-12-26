"""Per-worker resource selection. Import torch only after device initialization."""
from functools import lru_cache


def topology(cubes, vectors, limits=None):
    """CANN device limits can influence native tiling even on a bigger chip."""
    p = (int(cubes), int(vectors))
    limits = limits or {}
    effective = tuple(min(x, int(limits.get(k) or x)) for x, k in
                      zip(p, ('cube_core_num', 'vector_core_num')))
    if min(*p, *effective) < 1:
        raise ValueError('Invalid NPU core counts')
    return dict(physical=list(p), effective=list(effective),
                grid=24 if effective[0] >= 24 and effective[1] >= 48 else 20)


@lru_cache(maxsize=16)
def device_topology(index):
    import torch
    props = torch.npu.get_device_properties(index)
    get_limit = getattr(torch.npu, 'get_device_limit', None)
    return topology(props.cube_core_num, props.vector_core_num, get_limit(index) if get_limit else None)


def expert_plan(resources, request='auto', *, overlap=False):
    """Choose only the T6 W1 and K320 W2 grid. Never change CANN limits."""
    if request not in ('auto','20','24'):
        raise ValueError('Expected auto, 20 or 24 for the expert grid')
    grid = resources['grid'] if request == 'auto' else int(request)
    if grid == 20:
        kernels = dict(w1_blocks=18, w1_mode=32, w2_blocks=20, w2_mode=10)
    else:
        kernels = dict(w1_blocks=24, w1_mode=12, w2_blocks=24, w2_mode=3)
    if overlap:
        kernels.update(w1_blocks=18, w1_mode=32,
                       shared_up_blocks=6 if grid==24 else 2,
                       shared_down_blocks=5 if grid==24 else 2)
    return {**resources, 'request':request, 'grid':grid, **kernels}


def ep_plan(resources, request='auto'):
    """Grid, W1/W2 column widths, schedules and final reduction splits."""
    if request not in ('auto','20','24'):
        raise ValueError('Expected auto, 20 or 24 for the EP8 grid')
    grid = resources['grid'] if request == 'auto' else int(request)
    target = [128,512,0,4,4] if grid==20 else [128,512,6,4,4]
    draft = [256,256,2,2,5] if grid==20 else [192,256,6,2,4]
    return {**resources, 'request':request, 'grid':grid, 'target':target, 'draft':draft}
