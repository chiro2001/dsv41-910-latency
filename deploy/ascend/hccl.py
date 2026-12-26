"""Launched by torchrun, separately from the model workers."""
from datetime import timedelta
import sys
import os
import torch
import torch_npu
import torch.distributed as dist

rank=int(os.environ['LOCAL_RANK'])
torch.npu.set_device(rank)
dist.init_process_group(backend='hccl',timeout=timedelta(minutes=5))
try:
    if dist.get_world_size()!=8:raise RuntimeError('Expected 8 HCCL ranks')
    for t in (5,6):
        x=torch.full((t,5120),rank+1,dtype=torch.bfloat16,device='npu')
        dist.all_reduce(x)
        if not (x.cpu()==36).all():raise RuntimeError('Wrong HCCL sum')
    if len(sys.argv)>1 and sys.argv[1]!='native':
        from reduce910 import preflight
        preflight(8,sys.argv[1])
    print('HCCL PASS',rank,flush=True)
finally:
    dist.destroy_process_group()
