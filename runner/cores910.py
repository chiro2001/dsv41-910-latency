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
