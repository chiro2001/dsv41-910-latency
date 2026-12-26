"""Execute the local part of EP8 AllGather for a 43-layer, single-DIE replay."""
from types import SimpleNamespace

import torch
import torch_npu as n

from moe.fast_moe import _gmm
from runner.ep8910 import _run


class Local:
    end = False

    def __init__(self, rank, mode):
        assert 0 <= rank < 8 and mode in (0, 1, 2)
        self.rank = rank
        self.mode = mode
        self.maps = {}

    def __call__(self, up, down, x, ids, p):
        e = up[0].shape[0]
        t, k = (6,6) if e == 48 else (5,3)
        assert e in (48,16) and x.shape == (t,5120) and ids.shape == p.shape == (t,k)
        assert ids.dtype == torch.int32 and p.dtype == torch.float32
        if self.mode == 2 or (self.mode == 1 and t == 6):
            layer = SimpleNamespace(w13_weight=up[0], w13_weight_scale=up[1].squeeze(1), w13_scale_bias=up[2],
                                    w2_weight=down[0], w2_weight_scale=down[1], w2_scale_bias=down[2])
            return _run(layer, x, ids, p, e, self.rank, lambda: None)[0]
        first = self.rank * e
        if e not in self.maps:
            assert not torch.npu.is_current_stream_capturing()
            owner = torch.full((e*8,), -1, dtype=torch.int32, device=x.device)
            owner[first:first+e] = torch.arange(e, dtype=torch.int32, device=x.device)
            self.maps[e] = owner
        probs = p * (self.maps[e][ids] != -1)
        q, idx, groups, sx = n.npu_moe_init_routing_v2(
            x, ids, active_num=t*k, expert_num=e*8, expert_tokens_num_type=1,
            expert_tokens_num_flag=True, active_expert_range=[first, first+e], quant_mode=1)
        mid, sm = torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2(
            x=q, weight=[up[0]], weight_scale=[up[1].squeeze(1)], x_scale=sx,
            group_list=groups, weight_assist_matrix=[up[2]],
            dequant_mode=0, group_list_type=1, swiglu_limit=10.)
        raw = _gmm(mid,sm,groups,down)
        return n.npu_moe_token_unpermute(raw, idx.abs(), probs=probs.bfloat16())
