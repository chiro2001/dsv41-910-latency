"""Inspect tie cases of the A3 BF16 -> INT8 route conversion."""
import argparse
import json
from pathlib import Path
import torch
import torch_npu as n
from a3_test import native_dispatch

ap = argparse.ArgumentParser()
ap.add_argument("--device", type=int, required=True)
ap.add_argument("--rows", type=int, default=96)
args = ap.parse_args()
torch.set_num_threads(4)
torch.npu.set_device(args.device)
torch.ops.load_library(str(Path(__file__).resolve().parent/"a3build"/"liblx_a3_moe.so"))
torch.manual_seed(4455)
device = f"npu:{args.device}"
ids = torch.arange(6, dtype=torch.int32).repeat(6, 1).to(device)
base = torch.randn(6, 5120, dtype=torch.bfloat16)
base = base.clamp(-3, 3)
nrows, bad = 0, 0
for step in range(0, args.rows, 6):
    x = base.clone()
    x[:, 0] = ((torch.arange(6)+step+96)/32.).bfloat16()
    dev = x.to(device)
    q, idx, group, s = torch.ops.lx_a3_moe.dispatch(dev, ids, 0, 16)
    ref, ir, gr, sr = native_dispatch(n, dev, ids, 16, 0, 16)
    for t in range(6):
        i = int(idx.cpu()[6*t])
        j = int(ir.cpu()[6*t])
        a, b = q[i].cpu().float(), ref[j].cpu().float()
        scale = s[i].cpu().item()
        scale_ref = sr[j].cpu().item()
        f = x[t].float()/scale
        differences = (a != b).nonzero().flatten()
        nrows += 1
        if len(differences) or scale != scale_ref:
            bad += 1
            sel = differences[:8]
            print(json.dumps(dict(peak=float(x[t, 0]), s=scale, sr=scale_ref,
                                  diff=len(differences), x=x[t,sel].tolist(), ratio=f[sel].tolist(),
                                  ours=a[sel].tolist(), native=b[sel].tolist())), flush=True)
print(json.dumps(dict(rows=nrows,bad=bad)))
