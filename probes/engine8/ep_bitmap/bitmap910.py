"""T6 AllGather EP8. The router produces one mask per token for the local W1."""
from collections import Counter
import os
from pathlib import Path

import torch


def install():
    from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter as Router
    from vllm.config import get_current_vllm_config
    import ep8910
    import trace910

    cfg = get_current_vllm_config()
    mode = os.environ['DSV41_EP_BITMAP']
    if not (__debug__ and mode in ('check', 'on') and cfg.load_config.load_format == 'dummy'
            and os.getenv('LX_A3_EP_ALLGATHER') == os.getenv('LX_EP_OVERLAP') == '1'
            and torch.distributed.get_world_size() == 8 and cfg.scheduler_config.max_num_seqs == 1
            and not getattr(ep8910, '_ep_eat', False)):
        raise RuntimeError('Expected A3 dummy EP8 with shared overlap and assertions')
    first = 48 * torch.distributed.get_rank()
    torch.ops.load_library(str(Path(__file__).resolve().parent / 'bitmap/rfhost.so'))
    orig = Router._compute_native_routing
    reference = torch.ops.lxr_ep8.up
    orig_fetch = trace910.fetch
    pending = []
    routers = set()
    counts = Counter()
    checks = {}
    audit = mode == 'check'
    if audit:
        for label in ('score', 'ids', 'calls', 'consume', 'idx', 'tags', 'scale', 'mid'):
            checks[label] = torch.zeros((), dtype=torch.int32, device='npu')

    def diff(key, a, b, active=None):
        assert a.shape == b.shape and a.dtype == b.dtype
        if a.dtype == torch.float32:
            a, b = a.view(torch.int32), b.view(torch.int32)
        wrong = a != b
        if active is not None:
            wrong = wrong & active
        checks[key].add_(wrong.any().int())

    def native(self, hidden_states, router_logits, indices_type, *, input_ids=None, input_ids_are_local=False):
        x, g = hidden_states, router_logits

        def fallback():
            return orig(self, x, g, indices_type, input_ids=input_ids, input_ids_are_local=input_ids_are_local)

        if not torch.npu.is_current_stream_capturing() or x.shape != (6, 5120) or g.shape != (6, 384):
            return fallback()
        if self.tid2eid is not None:
            return fallback()
        assert not pending
        b = self.e_score_correction_bias
        assert self.top_k == 6 and self.scoring_func == 'sqrtsoftplus'
        assert self.routed_scaling_factor == 1.5 and self.eplb_state is None
        assert self.num_expert_group in (1, None) and self.topk_group in (1, None)
        assert g.dtype == b.dtype == torch.float32 and indices_type in (torch.int32, torch.int64, None)
        assert x.is_contiguous() and x.dtype == torch.bfloat16
        assert self.bias_vl is not None and input_ids is not None
        tokens = input_ids if input_ids_are_local else self._prepare_routing_input_ids(input_ids, g.shape[0])
        v, raw, q, s = torch.ops.lxr_us17.choose(g, b, x, 1, first, tokens, self.bias_vl, self.image_sentinel_lo)
        ids = raw[:36].view(6, 6)
        if audit:
            p, j = fallback()
            diff('score', v, p)
            diff('ids', ids, j.int())
            checks['calls'].add_(1)
        pending.append((x, ids, q, s, raw))
        routers.add(id(self))
        counts['produce'] += 1
        return v, ids if indices_type is None else ids.to(indices_type)

    def apply(x, ids, *args):
        if not pending:
            return reference(x, ids, *args)
        item, chosen, q, s, raw = pending.pop()
        assert x.data_ptr() == item.data_ptr() and len(args) == 6
        assert ids.shape == (6, 6) and tuple(args[-3:]) == (first, 128, 6)
        v = torch.ops.lxr_us17.up(q, s, raw, *args, 8, 18, 0)
        if audit:
            diff('consume', chosen, ids)
            w = reference(x, ids, *args)
            diff('idx', v[2], w[2])
            diff('tags', v[3], w[3])
            active = w[3] >= 0
            diff('scale', v[1], w[1], active)
            diff('mid', v[0], w[0], active[:, None])
        counts['consume'] += 1
        return v

    def fetch(*args, **kwargs):
        result = orig_fetch(*args, **kwargs)
        assert not pending and counts['produce'] == counts['consume'] > 0, counts
        assert len(routers) == 40 and counts['produce'] % 40 == 0, counts
        values = {k: int(v.item()) for k, v in checks.items()}
        if audit and (values['calls'] <= 0 or any(v for k, v in values.items() if k != 'calls')):
            raise RuntimeError(('T6 bitmap audit failed', values))
        result['hooks']['bitmap910'] = dict(mode=mode, layers=len(routers), captures=dict(counts), audit=values)
        return result

    Router._compute_native_routing = native
    torch.ops.lxr_ep8.up = apply
    trace910.fetch = fetch
