"""Check equivalent attention slices against the installed Ascend V4.1 ops.

The driver supplies dummy tensors and batch metadata. It does not start vLLM,
or stand in for an engine accuracy / throughput evaluation.
"""
from types import SimpleNamespace as NS

import torch
import torch_npu

from attention910 import Attention910, AttentionPlan, BF16
from verify_attention import close


def check(plan):
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl
    from vllm_ascend.models.deepseek_v4.grouped_wo_a import grouped_wo_a_projection
    from vllm_ascend.ops.triton.compressor.compressor_triton import compressor_from_projected

    d = plan.device
    native = AttentionPlan(d, tp=plan.tp, max_len=plan.max_len, backend="smla")
    for i in (0, 2, 3, 20, 21, 40):
        layer = Attention910(plan, i)
        t = 5 if layer.draft else 6
        r = layer.ratio
        layer.swa.normal_()
        if r:
            layer.long.normal_()
        if i == 2:
            layer.ring.normal_()
        impl = object.__new__(AscendDSAV41Impl)
        # Projection and attention are isolated. The source cache and full
        # sorted selection are supplied below. QLI itself has a separate test.
        impl.role = NS(is_index_source=False, is_kv_source=False, has_long_context=bool(r), compress_ratio=r)
        impl.topology = NS(index_topk=512)
        impl.multistream_dsv4_dsa_overlap = False
        joined, scale = layer.qkv
        if torch_npu.get_npu_format(joined) == 29:
            joined = torch_npu.npu_format_cast(joined, 2)
        qa_w = joined[:, :1280].contiguous(), scale[:1280].contiguous()
        kv_w = joined[:, 1280:].contiguous(), scale[1280:].contiguous()
        cache = torch.zeros(native.swa_cap, 512, dtype=BF16, device=d)
        attn = NS(
            wq_a=lambda z: native.qmm(native.quant(z), qa_w),
            wkv=lambda z: native.qmm(native.quant(z), kv_w),
            wq_b=lambda z: native.qmm(native.quant(z), layer.qb),
            q_norm=lambda z: native.rms(z, layer.q_gamma),
            kv_norm=lambda z: native.rms(z, layer.kv_gamma),
            head_dim=512, nope_head_dim=448, softmax_scale=512**-0.5, attn_sink=layer.sink,
            rotary_emb=NS(layername="test"), packed_cache_ops=None,
            dsa_attn=NS(swa_cache_layer=NS(kv_cache=cache.view(-1, 128, 1, 512))))
        for start in (0, 127, 250, 505, 506):
            if start + t > plan.max_len:
                continue
            x = torch.randn(t, 5120, dtype=BF16, device=d)
            p = torch.arange(start, start + t, device=d)
            step = plan.prepare(p, draft=layer.draft)
            refstep = native.prepare(p, draft=layer.draft)
            spec = refstep.native[r]
            n = torch.arange(native.swa_cap, device=d) % plan.swa_cap
            cache.copy_(layer.swa.index_select(0, n))
            slot_map = torch.stack([p // 128, p % 128], 1).int()
            swa = NS(num_actual_tokens=t, num_reqs=1, slot_mapping=slot_map, block_table=native.bt,
                     query_start_loc=native.starts[t], seq_lens=spec["seqused_ori_kv"],
                     ori_sparse_indices=spec["ori_sparse_indices"], ori_topk_length=spec["ori_topk_length"],
                     replay_block_table=None, ori_mask_mode=spec["ori_mask_mode"], ori_win_left=127,
                     ori_win_right=0, smla_metadata=spec["metadata"])
            comp = NS(block_table=native.bt, cache_seq_lens=spec["seqused_cmp_kv"],
                      cmp_residual=spec["cmp_residual_kv"], smla_metadata=spec["metadata"])
            meta = NS(swa=swa, attention=comp, rope=lambda *_: refstep.rope[bool(r)][:2])
            qref, _ = impl._preprocess(attn, x, meta, meta)
            q = layer.project(x, step)
            src = None
            delta = {"q": close(q.cpu(), qref.cpu(), 0.025, "Q"),
                     "swa": close(layer.swa[step.slots.flatten().long()].cpu(),
                                  cache[start:start + t].cpu(), 0.006, "SWA")}
            if r:
                src = native.long_kv[layer.src]
                src[:layer.long.shape[0]].copy_(layer.long)
            if i in (2, 20):
                if i == 2:
                    ring = torch.zeros(2, 32, 1024, dtype=torch.float32, device=d)
                    ring[1].copy_(layer.ring)
                    kv = x.float() @ layer.fc[:, :512].float().contiguous()
                    gate = x.float() @ layer.fc[:, 512:].float().contiguous()
                    controls = torch.tensor([[start], [6], [0], [0], [1]], dtype=torch.int32, device=d)
                    latent = compressor_from_projected(
                        kv, gate, ring, controls, torch.empty_like(kv, dtype=BF16),
                        max_query_len=6, num_cores=6, prev_rows=None, prev_row_indices=None)
                    latent = latent[(1 - start % 2)::2].contiguous()
                    slots, rope = refstep.pair_slots, refstep.pair_rope
                else:
                    latent = x @ layer.fc
                    slots, rope = refstep.slots, refstep.rope[True]
                latent = native.rms(latent, layer.comp_gamma)
                impl._apply_rotary(attn, latent.view(-1, 1, 512), *rope[:2])
                native.scatter(src, slots, latent)
                layer.publish(x, step)
                delta["publish"] = close(layer.long[slots.view(-1).long()].cpu(), latent.cpu(), 0.012, "long")
                if i == 2:
                    delta["ring"] = close(layer.ring.cpu(), ring[1].cpu(), 0.008, "ring")
            ids = spec["cmp_sparse_indices"].squeeze(1) if r else None
            src = src.view(-1, 128 // r, 1, 512) if r else None
            ref = impl._forward_attention(attn, qref, meta, ids, source_cache=src)
            y = layer.attend(q, step)
            delta["attention"] = close(y.cpu(), ref.cpu(), 0.028, "attention")
            impl._apply_rotary(attn, ref, *refstep.rope[bool(r)][:2], inverse=True)
            a = grouped_wo_a_projection(ref.view(t, plan.groups, 4096), layer.oa.contiguous(),
                                        None, plan.groups, False)
            oref = a.reshape(t, -1) @ layer.ob
            out = layer.output(y, step)
            delta["out"] = close(out.cpu(), oref.cpu(), 0.03, "output")
            print("vllm_component_delta", i, start, delta, flush=True)
